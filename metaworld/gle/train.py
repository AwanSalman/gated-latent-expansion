"""Training: base model (Sec. II), skill add-ons (Sec. III), and baselines.

Methods for a new skill
  ours      gated add-on with its own latent z_k (proposal)
  no_zk     same add-on without z_k (TAIL-like ablation)
  finetune  train the whole model on the new task (new task row in the embeddings)
  replay    finetune, with part of each batch drawn from stored demos of old tasks
  scratch   a fresh model trained only on the new task
Modifiers support ours / no_zk only (the base model has no input for s+).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .config import to_cfg, to_dict
from .data.dataset import Bank, load_demos, mixed_batch, norm_stats
from .models import Discriminator, Encoder, Generator
from .utils import Logger, get_device, set_seed

# ----------------------------------------------------------------------------- losses


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def chunk_l1(a_hat, a, mask):
    return masked_mean((a_hat - a).abs().mean((-1, -2)), mask)


def kl_loss(mu, lv):
    return (-0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1)).mean()


def gan_step(batch, gen, enc, disc, enc_params, opt_g, opt_d, lam, latent_dim, extra=None):
    """One BicycleGAN-style step (cVAE-GAN branch + cLR-GAN branch).

    gen(batch, z, branch) -> chunks;  enc(batch) -> (mu, logvar);  disc(batch, a) -> logits.
    branch is "rec" (z from the encoder) or "gen" (random z).
    """
    a, mask = batch["a"], batch["mask"]
    B = a.shape[0]
    logs = {}
    loss = 0.0
    fakes = []
    if latent_dim > 0:
        mu, lv = enc(batch)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        a_rec = gen(batch, z, "rec")
        z_r = torch.randn(B, latent_dim, device=a.device)
        a_gen = gen(batch, z_r, "gen")
        # latent recovery trains G only (as in BicycleGAN): freeze E for this term
        for p in enc_params:
            p.requires_grad_(False)
        mu2, _ = enc({**batch, "a": a_gen})
        for p in enc_params:
            p.requires_grad_(True)
        lat = (mu2 - z_r).abs().mean()
        kl = kl_loss(mu, lv)
        loss = loss + lam.lam_lat * lat + lam.lam_kl * kl
        logs.update(lat=lat.item(), kl=kl.item())
        fakes = [a_rec, a_gen]
    else:
        a_rec = gen(batch, None, "rec")
        fakes = [a_rec]
    rec = chunk_l1(a_rec, a, mask)
    loss = loss + lam.lam_rec * rec
    logs["rec"] = rec.item()
    if lam.lam_adv > 0:
        adv = sum(masked_mean(F.softplus(-disc(batch, f)), mask) for f in fakes) / len(fakes)
        loss = loss + lam.lam_adv * adv
        logs["g_adv"] = adv.item()
    if extra is not None:
        x, name, w = extra(batch)
        loss = loss + w * x
        logs[name] = x.item()
    opt_g.zero_grad(set_to_none=True)
    loss.backward()
    opt_g.step()
    if lam.lam_adv > 0:
        r1_gamma = float(lam.get("r1_gamma", 0.0))
        a_real = a.detach().requires_grad_(True) if r1_gamma > 0 else a
        real_logits = disc(batch, a_real)
        real = masked_mean(F.softplus(-real_logits), mask)
        fake = sum(masked_mean(F.softplus(disc(batch, f.detach())), mask) for f in fakes) / len(fakes)
        d_loss = real + fake
        if r1_gamma > 0:
            # R1 penalty (Mescheder et al., 2018): keep D smooth on real data so it cannot win outright
            g, = torch.autograd.grad((real_logits * mask).sum(), a_real, create_graph=True)
            r1 = masked_mean(g.pow(2).flatten(2).sum(-1), mask)
            d_loss = d_loss + 0.5 * r1_gamma * r1
            logs["r1"] = r1.item()
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()
        logs["d"] = d_loss.item()
    logs["loss"] = loss.item()
    return logs


# ----------------------------------------------------------------------------- ckpt


def save_ckpt(path, cfg, meta, G, E=None, D=None, Ek=None, Dk=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(cfg=to_dict(cfg), meta=meta, G=G.state_dict(),
                    E=E.state_dict() if E is not None else None,
                    D=D.state_dict() if D is not None else None,
                    Ek=Ek.state_dict() if Ek is not None else None,
                    Dk=Dk.state_dict() if Dk is not None else None,
                    skill_cfg=G.skill_cfg), path)


def load_ckpt(path, device):
    """Rebuild G, E, D (and Ek, Dk for a skill checkpoint) from a checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg, meta = to_cfg(ck["cfg"]), ck["meta"]
    sd, ad, nT, H = meta["sd"], meta["ad"], len(meta["tasks"]), cfg.chunk.horizon
    G = Generator(sd, ad, nT, cfg).to(device)
    for name, sc in ck["skill_cfg"].items():
        G.add_skill(name, sc["kind"], sc["zk_dim"], sc["splus_dim"], cfg.skill)
    G.load_state_dict(ck["G"])
    E = D = Ek = Dk = None
    if ck["E"] is not None:
        E = Encoder(sd, ad, H, cfg.model.z_dim, nT, 0, cfg).to(device)
        E.load_state_dict(ck["E"])
    if ck["D"] is not None:
        D = Discriminator(sd, ad, H, nT, cfg).to(device)
        D.load_state_dict(ck["D"])
    sk = meta.get("skill")
    if sk is not None:
        sc = ck["skill_cfg"][sk["name"]]
        if ck["Ek"] is not None:
            Ek = Encoder(sd, ad, H, sc["zk_dim"], nT if sc["kind"] == "modifier" else 0,
                         sc["splus_dim"], cfg).to(device)
            Ek.load_state_dict(ck["Ek"])
        if ck["Dk"] is not None and D is not None:
            Dk = D.copy_for_skill(sc["kind"], sc["splus_dim"])
            Dk.load_state_dict(ck["Dk"])
    return dict(cfg=cfg, meta=meta, G=G, E=E, D=D, Ek=Ek, Dk=Dk)


def _adam(params, lr, betas):
    return torch.optim.Adam(params, lr=lr, betas=tuple(betas))


def _stats_t(stats):
    return {k: torch.as_tensor(v) for k, v in stats.items()}


# ----------------------------------------------------------------------------- base


def train_base(cfg, out_dir, seed=0):
    set_seed(seed)
    dev = get_device(cfg.device)
    tasks = list(cfg.tasks.base)
    demos = [load_demos(cfg.data_dir, "base", t) for t in tasks]
    stats = norm_stats(demos, cfg.data.normalize_actions)
    bank = Bank(demos, range(len(tasks)), stats, cfg, dev)
    sd, ad, H = bank.s.shape[-1], bank.a.shape[-1], cfg.chunk.horizon
    G = Generator(sd, ad, len(tasks), cfg).to(dev)
    E = Encoder(sd, ad, H, cfg.model.z_dim, len(tasks), 0, cfg).to(dev)
    D = Discriminator(sd, ad, H, len(tasks), cfg).to(dev)
    tb = cfg.train_base
    opt_g = _adam(list(G.parameters()) + list(E.parameters()), tb.lr_g, tb.betas)
    opt_d = _adam(D.parameters(), tb.lr_d, tb.betas)
    gen = lambda b, z, br: G(b["s"], z, b["c"])
    enc = lambda b: E(b["s"], b["a"], b["mask"], b["c"])
    disc = lambda b, a: D(b["s"], a, b["c"])
    log = Logger(os.path.join(out_dir, "train_log.jsonl"), tb.log_every)
    print(f"[base] tasks={tasks} episodes={bank.n} sd={sd} ad={ad} device={dev}")
    for step in range(1, tb.steps + 1):
        logs = gan_step(bank.sample(tb.batch), gen, enc, disc, list(E.parameters()),
                        opt_g, opt_d, tb, cfg.model.z_dim)
        log.log(step, logs)
    G.update_w_avg(tb.w_avg_samples)
    meta = dict(type="base", tasks=tasks, sources=[["base", t, None] for t in tasks],
                sd=sd, ad=ad, stats=stats, seed=seed)
    path = os.path.join(out_dir, "model.pt")
    save_ckpt(path, cfg, meta, G, E, D)
    print(f"[base] saved {path}")
    return path


# ----------------------------------------------------------------------------- skills


def train_skill(cfg, base_path, name, kind, method, out_dir, n_demos=None, seed=0):
    """kind: 'task' (new task `name`) or 'modifier' (trained on cfg.tasks.modifier.base_tasks)."""
    set_seed(seed)
    dev = get_device(cfg.device)
    if method in ("finetune", "replay", "scratch"):
        assert kind == "task", "baselines are for new tasks only"
        return _train_joint(cfg, base_path, name, method, out_dir, n_demos, seed)
    assert method in ("ours", "no_zk")
    ck = load_ckpt(base_path, dev)
    G, E, D, meta = ck["G"], ck["E"], ck["D"], dict(ck["meta"])
    for m in (G, E, D):
        m.requires_grad_(False)
    stats, tasks = meta["stats"], meta["tasks"]
    if kind == "task":
        demos = [load_demos(cfg.data_dir, "new", name, n_demos)]
        cids = [0]
    else:
        mtasks = list(cfg.tasks.modifier.base_tasks)
        demos = [load_demos(cfg.data_dir, "modifier", t, n_demos) for t in mtasks]
        cids = [tasks.index(t) for t in mtasks]
    bank = Bank(demos, cids, stats, cfg, dev)
    sd, ad, H = meta["sd"], meta["ad"], cfg.chunk.horizon
    splus_dim = demos[0]["splus"].shape[1] if kind == "modifier" else 0
    zk_dim = cfg.skill.zk_dim if method == "ours" else 0
    G.add_skill(name, kind, zk_dim, splus_dim, cfg.skill)
    Ek = None
    if zk_dim > 0:
        Ek = Encoder(sd, ad, H, zk_dim, len(tasks) if kind == "modifier" else 0,
                     splus_dim, cfg).to(dev)
    Dk = D.copy_for_skill(kind, splus_dim)
    Dk.requires_grad_(True)
    ts = cfg.train_skill
    g_params = G.skill_parameters(name) + (list(Ek.parameters()) if Ek is not None else [])
    opt_g = _adam(g_params, ts.lr, ts.betas)
    opt_d = _adam(Dk.parameters(), ts.lr_d, ts.betas)
    zero_c = lambda b: torch.zeros_like(b["c"])

    if kind == "task":
        gen = lambda b, z, br: G(b["s"], skill=name, zk=z)
        enc = lambda b: Ek(b["s"], b["a"], b["mask"])
        disc = lambda b, a: Dk(b["s"], a, zero_c(b))
        extra = None
    else:
        def base_z(b, br):
            if br == "rec":  # z of the demo under the (frozen) base encoder
                with torch.no_grad():
                    return E(b["s"], b["a"], b["mask"], b["c"])[0]
            return torch.randn(b["s"].shape[0], G.z_dim, device=dev)

        gen = lambda b, z, br: G(b["s"], base_z(b, br), b["c"], skill=name, zk=z, s_plus=b["splus"])
        enc = lambda b: Ek(b["s"], b["a"], b["mask"], b["c"], b["splus"])
        disc = lambda b, a: Dk(b["s"], a, b["c"], b["splus"])

        def extra(b):  # L_keep, Eq. (3): sum over steps of the per-step L2 change
            z = torch.randn(b["s"].shape[0], G.z_dim, device=dev)
            zk = torch.randn(b["s"].shape[0], zk_dim, device=dev) if zk_dim > 0 else None
            a_on = G(b["s"], z, b["c"], skill=name, zk=zk, s_plus=b["splus"])
            with torch.no_grad():
                a_off = G(b["s"], z, b["c"])
            keep = masked_mean((a_on - a_off).norm(dim=-1).sum(-1), b["mask"])
            return keep, "keep", ts.lam_keep

    log = Logger(os.path.join(out_dir, "train_log.jsonl"), ts.log_every)
    print(f"[skill] {kind} {name} method={method} episodes={bank.n} zk_dim={zk_dim}")
    enc_params = list(Ek.parameters()) if Ek is not None else []
    for step in range(1, ts.steps + 1):
        logs = gan_step(bank.sample(ts.batch), gen, enc, disc, enc_params, opt_g, opt_d,
                        ts, zk_dim, extra)
        log.log(step, logs)
    meta.update(type="skill", skill=dict(name=name, kind=kind, method=method,
                                         n_demos=n_demos, base=base_path,
                                         mod_tasks=list(cfg.tasks.modifier.base_tasks)
                                         if kind == "modifier" else None), seed=seed)
    path = os.path.join(out_dir, "model.pt")
    save_ckpt(path, cfg, meta, G, E, D, Ek, Dk)
    print(f"[skill] saved {path}")
    return path


def _train_joint(cfg, init_path, task, method, out_dir, n_demos, seed):
    """finetune / replay (start from init_path) or scratch (fresh model)."""
    dev = get_device(cfg.device)
    init = load_ckpt(init_path, dev)
    stats = init["meta"]["stats"]  # same normalization everywhere
    new_demos = load_demos(cfg.data_dir, "new", task, n_demos)
    sd, ad, H = init["meta"]["sd"], init["meta"]["ad"], cfg.chunk.horizon
    if method == "scratch":
        tasks, sources = [task], [["new", task, n_demos]]
        G = Generator(sd, ad, 1, cfg).to(dev)
        E = Encoder(sd, ad, H, cfg.model.z_dim, 1, 0, cfg).to(dev)
        D = Discriminator(sd, ad, H, 1, cfg).to(dev)
    else:
        G, E, D = init["G"], init["E"], init["D"]
        for m in (G, E, D):
            m.add_task()
        tasks = init["meta"]["tasks"] + [task]
        sources = init["meta"]["sources"] + [["new", task, n_demos]]
    c_new = len(tasks) - 1
    new_bank = Bank([new_demos], [c_new], stats, cfg, dev)
    old_bank = None
    if method == "replay":
        old = [load_demos(cfg.data_dir, k, t, n) for k, t, n in sources[:-1]]
        old_bank = Bank(old, range(len(old)), stats, cfg, dev)
    ts, tb = cfg.train_skill, cfg.train_base
    opt_g = _adam(list(G.parameters()) + list(E.parameters()), ts.lr, ts.betas)
    opt_d = _adam(D.parameters(), ts.lr_d, ts.betas)
    gen = lambda b, z, br: G(b["s"], z, b["c"])
    enc = lambda b: E(b["s"], b["a"], b["mask"], b["c"])
    disc = lambda b, a: D(b["s"], a, b["c"])
    steps = tb.steps if method == "scratch" else ts.steps
    r = cfg.baselines.replay_ratio
    log = Logger(os.path.join(out_dir, "train_log.jsonl"), ts.log_every)
    print(f"[{method}] task={task} tasks={tasks} steps={steps}")
    for step in range(1, steps + 1):
        if old_bank is not None:
            batch = mixed_batch([(old_bank, r), (new_bank, 1 - r)], ts.batch)
        else:
            batch = new_bank.sample(ts.batch)
        logs = gan_step(batch, gen, enc, disc, list(E.parameters()), opt_g, opt_d, ts,
                        cfg.model.z_dim)
        log.log(step, logs)
    G.update_w_avg(tb.w_avg_samples)
    meta = dict(type="joint", method=method, tasks=tasks, sources=sources, sd=sd, ad=ad,
                stats=stats, seed=seed, init=init_path)
    path = os.path.join(out_dir, "model.pt")
    save_ckpt(path, cfg, meta, G, E, D)
    print(f"[{method}] saved {path}")
    return path
