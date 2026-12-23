"""Train one RGB Cube skill with the released recipe, data and update budget.

    python -m rgb_baselines.train --method {ours,finetune,tail,replay} --task waypoint --data data/waypoint --out runs/x [--base models/base.pt]

ours      released gated adapter (frozen base, new 16-D skill latent)
finetune  same model and losses, but the shared action generator is also trained
tail      same adapter with the skill latent fixed to zero (TAIL-like, no new latent)
replay    finetune + experience replay: every step also reconstructs a batch of stored base
          demonstrations through the shared generator (codes from the frozen base encoder),
          weighted like the new skill's reconstruction (--replay-weight, default 1).
          With --replay-skill it also rehearses an earlier fine-tuned skill's demos through that
          skill's own frozen add-ons and the shared generator (sequential replay).
dorm      DoRM (Wu et al., NeurIPS 2023): frozen base generator + a new mapping network and new
          per-block affine layers (copies of the base's), style = a*new + (1-a)*base (--dorm-alpha);
          no LoRA, no context modulation. --dorm-context also feeds the skill's RGB context into the
          new mapping network (zero-initialised).
Any method also takes --diversity-weight W [--diversity-tau T] (DSGAN-style mode-seeking term: reward
different skill codes for producing different action chunks on the same observations) and --free-bits F
(the encoder's KL is not penalised below F nats per latent dimension).
All remaining arguments go to rgb_cube.train unchanged.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


def install_replay(trainer, data, weight, batch, seed, run, skill_replay=None):
    """Add the replay term to the trainer's (single, per-step) reconstruction loss."""
    import torch
    from visual_cube16.batchstream import BatchStream
    from visual_cube16.dataset import Episodes, chunks

    state = {}
    make_policy, reconstruction = trainer.SkillPolicy, trainer.reconstruction

    def skill_policy(*args, **kwargs):
        state["model"] = model = make_policy(*args, **kwargs)
        return model

    def replay_loss(model):
        if "stream" not in state:
            dataset = Episodes(str(data), "base")
            state["stream"] = BatchStream(dataset, batch, seed + 909)
            device = next(model.parameters()).device
            state["cache"] = trainer.FrozenVisualCache(model.base_vision, dataset, device)
            state["device"] = device
            state["episodes"] = len(dataset)
        stream, device = state["stream"], state["device"]
        sample = {key: value.to(device) for key, value in next(stream).items()}
        actions, lengths = sample["actions"], sample["lengths"]
        visual = state["cache"].encode(sample["images"], sample["observations"], stream.current_indices())
        with torch.no_grad():
            mu, logvar = model.actor.original_encoder(visual.repeat_interleave(8, 1), actions, lengths)
            code = mu + (.5 * logvar).exp() * torch.randn_like(mu)
        target, mask = chunks(actions, lengths)
        output = trainer.logits(model.actor.active_backbone, visual, code[:, None].expand(-1, visual.shape[1], -1))
        return reconstruction(output.tanh(), target, mask, output, legacy=True)

    def skill_replay_loss(model):
        """Earlier skill's demos through its own frozen add-ons and the shared generator being trained."""
        from visual_latent16.models import load_base, load_skill
        if "skill" not in state:
            device = next(model.parameters()).device
            earlier_base, _ = load_base(str(skill_replay["base"]), device)
            skill, _ = load_skill(str(skill_replay["checkpoint"]), earlier_base, device)
            skill.eval().requires_grad_(False)
            if skill.actor.active_backbone is None:
                raise ValueError("Skill replay needs a fine-tuned (finetune/replay) earlier skill")
            skill.actor.active_backbone = model.actor.active_backbone  # share the generator being trained
            dataset = Episodes(str(skill_replay["data"]), skill_replay["task"])
            state["skill"], state["skill_stream"] = skill, BatchStream(dataset, batch, seed + 910)
            state["skill_cache"] = trainer.FrozenVisualCache(skill.base_vision, dataset, device)
            state["skill_episodes"] = len(dataset)
        skill, stream, device = state["skill"], state["skill_stream"], state["device"]
        sample = {key: value.to(device) for key, value in next(stream).items()}
        actions, lengths = sample["actions"], sample["lengths"]
        visual = state["skill_cache"].encode(sample["images"], sample["observations"], stream.current_indices())
        with torch.no_grad():
            context, _ = skill.vision(sample["own_images"], valid_steps=sample["observations"])
            repeated = visual.repeat_interleave(8, 1)
            base_code = visual.new_zeros((len(actions), 16))
            mu, logvar = skill.encoder(repeated, actions, context.repeat_interleave(8, 1), base_code, lengths)
            code = mu + (.5 * logvar).exp() * torch.randn_like(mu)
        expand = lambda value: value[:, None].expand(-1, visual.shape[1], -1)
        predicted, output = skill.actor(visual, expand(base_code), expand(code), context, return_logits=True)
        target, mask = chunks(actions, lengths)
        return reconstruction(predicted, target, mask * sample["loss_weights"][..., None], output, legacy=True)

    def reconstruction_with_replay(pred, target, mask, logits, legacy=False):
        loss = reconstruction(pred, target, mask, logits, legacy=legacy)
        model = state.get("model")
        if model is not None and model.training and torch.is_grad_enabled():
            replay = replay_loss(model)
            row = dict(replay=float(replay.detach()), base_episodes=state["episodes"])
            loss = loss + weight * replay
            if skill_replay:
                earlier = skill_replay_loss(model)
                row.update(skill_replay=float(earlier.detach()), skill_episodes=state["skill_episodes"])
                loss = loss + weight * earlier
            state["calls"] = state.get("calls", 0) + 1
            if state["calls"] % 25 == 0:
                with (run / "replay_loss.jsonl").open("a") as log:
                    log.write(json.dumps(dict(step=state["calls"], **row)) + "\n")
        return loss

    trainer.SkillPolicy = skill_policy
    trainer.reconstruction = reconstruction_with_replay
    run.mkdir(parents=True, exist_ok=True)
    (run / "REPLAY.json").write_text(json.dumps(dict(
        data=str(data), weight=weight, batch=batch,
        loss="legacy reconstruction through the shared generator, codes from the frozen base encoder",
        skill_replay=None if not skill_replay else {k: str(v) for k, v in skill_replay.items()},
        skill_loss="earlier skill's demos through its frozen add-ons + the shared generator, codes from its frozen encoder")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("ours", "finetune", "tail", "replay", "dorm"), required=True)
    parser.add_argument("--latent-scale", type=float, default=1.,
                        help="Multiply the latent-cycle weight of the shared recipe (0.5)")
    parser.add_argument("--cycle-every", type=int, help="Apply the latent-cycle term every N steps (recipe: 4)")
    parser.add_argument("--cycle-batch", type=int, help="Episodes per latent-cycle step (recipe: 4)")
    parser.add_argument("--keep", type=float, help="Preservation weight toward the frozen base (recipe: 0.1)")
    parser.add_argument("--replay-data", type=Path, default=Path("data/base/data"),
                        help="Base demonstrations (rgb_cube.data --task base output + /data)")
    parser.add_argument("--replay-weight", type=float, default=1.)
    parser.add_argument("--dorm-alpha", type=float, default=1.,
                        help="DoRM style mixing weight of the new M&A module (paper Eq. 3)")
    parser.add_argument("--dorm-context", action="store_true",
                        help="DoRM variant: the new mapping network also sees the skill's RGB context")
    parser.add_argument("--adapter-rank", type=int, help="Override the released LoRA rank (8) of the skill adapter")
    parser.add_argument("--diversity-weight", type=float, default=0.)
    parser.add_argument("--diversity-tau", type=float, default=1.)
    parser.add_argument("--diversity-batch", type=int, default=8)
    parser.add_argument("--free-bits", type=float, default=0., help="KL floor per latent dimension (nats)")
    parser.add_argument("--seed", type=int, help="Override the released per-skill training seed (Waypoint 44, Keepout 43)")
    parser.add_argument("--save-every", type=int, help="Override the released checkpoint interval (Waypoint 3000)")
    parser.add_argument("--replay-skill", type=Path, help="Earlier fine-tuned skill checkpoint to rehearse too")
    parser.add_argument("--replay-skill-task", default="waypoint")
    parser.add_argument("--replay-skill-data", type=Path, help="Its rendered data + /teacher (e.g. data/waypoint/teacher)")
    parser.add_argument("--replay-skill-base", type=Path, default=Path("models/base.pt"),
                        help="The base that earlier skill was trained from")
    args, rest = parser.parse_known_args()
    import visual_cube16.train_posterior_sample as trainer
    recipe = trainer.recipe_for

    def recipe_for(task, name):
        cfg = recipe(task, name)
        changes = dict(latent=cfg.latent * args.latent_scale)
        for field in ("cycle_every", "cycle_batch", "keep"):
            if getattr(args, field) is not None:
                changes[field] = getattr(args, field)
        return replace(cfg, **changes)

    trainer.recipe_for = recipe_for  # the run's config.json records the recipe actually used
    published = trainer.published_adapter_config

    def adapter_config(skill):
        config = published(skill)
        if args.method in ("finetune", "replay"):
            config = replace(config, finetune_base=True)
        elif args.method == "tail":
            config = replace(config, no_new_latent=True)
        elif args.method == "dorm":
            config = replace(config, dorm=True, dorm_alpha=args.dorm_alpha, dorm_context=args.dorm_context)
        return config

    trainer.published_adapter_config = adapter_config
    if args.diversity_weight or args.free_bits:
        out = argparse.ArgumentParser(add_help=False)
        out.add_argument("--out", type=Path, required=True)
        run = out.parse_known_args(rest)[0].out
        run.mkdir(parents=True, exist_ok=True)
        (run / "DIVERSITY.json").write_text(json.dumps(dict(
            weight=args.diversity_weight, tau=args.diversity_tau, batch=args.diversity_batch, free_bits=args.free_bits,
            loss="-weight * mean(min(masked mean|G(x,z1)-G(x,z2)| / mean|z1-z2|, tau)); KL per dim floored at free_bits")))
        trainer.DIVERSITY.update(weight=args.diversity_weight, tau=args.diversity_tau, batch=args.diversity_batch)
        if args.free_bits:
            import torch
            floor = args.free_bits

            def kl_free_bits(mu, logvar):
                per_dim = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean(0)
                return torch.clamp(per_dim, min=floor).sum()

            trainer.kl_loss = kl_free_bits
    if args.method == "replay":
        known = argparse.ArgumentParser(add_help=False)
        known.add_argument("--out", type=Path, required=True)
        known.add_argument("--batch", type=int, default=8)
        known.add_argument("--task", required=True)
        paths, _ = known.parse_known_args(rest)
        seed = args.seed if args.seed is not None else {"waypoint": 44, "keepout": 43}.get(paths.task, 43)
        skill_replay = None
        if args.replay_skill:
            skill_replay = dict(checkpoint=args.replay_skill, task=args.replay_skill_task,
                                data=args.replay_skill_data or Path("data") / args.replay_skill_task / "teacher",
                                base=args.replay_skill_base)
        install_replay(trainer, args.replay_data, args.replay_weight, paths.batch, seed, paths.out, skill_replay)
    overrides = {"--seed": args.seed, "--adapter-rank": args.adapter_rank, "--save-every": args.save_every}
    if any(value is not None for value in overrides.values()):
        fit = trainer.main

        def fit_with_overrides():  # rgb_cube.train passes the released seed and rank; replace them
            for flag, value in overrides.items():
                if value is not None:
                    index = sys.argv.index(flag)
                    sys.argv[index + 1] = str(value)
            fit()

        trainer.main = fit_with_overrides
    sys.argv = [sys.argv[0], *rest]
    from rgb_cube.train import main as train
    train()


if __name__ == "__main__":
    main()
