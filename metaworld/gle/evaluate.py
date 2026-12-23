"""Closed-loop evaluation and the metrics from Sec. V.

Rollouts: sample z (and z_k) once per attempt, predict a 16-step chunk, execute the first
`exec_steps`, replan. Stop at success or max_steps.

Metrics
  success                        per task
  old-task success               base tasks with the add-on switched off (ours) /
                                 old task rows of a finetuned model (baselines)
  mode share / coverage          modes of successful rollouts vs modes in the demos
  fixed-latent consistency       for a fixed z_k (or z), how often runs give the same mode
  keep-out                       success without entering the zone, zone entry rate,
                                 detour side, clearance, deviation from the base motion
"""
from __future__ import annotations

import numpy as np
import torch

from .config import parse_override, set_by_path, to_cfg
from .data.dataset import load_demos
from .envs import make_env
from .envs.common import min_zone_clearance, place_zone
from .train import load_ckpt


class Policy:
    """Wraps the generator: raw state in, raw action chunk out."""

    def __init__(self, G, stats, device, c=None, skill=None):
        self.G, self.dev, self.c, self.skill = G, device, c, skill
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.s_mean, self.s_std = t(stats["s_mean"]), t(stats["s_std"])
        self.a_mean, self.a_std = t(stats["a_mean"]), t(stats["a_std"])
        self.zk_dim = G.skill_cfg[skill]["zk_dim"] if skill is not None else 0
        self.kind = G.skill_cfg[skill]["kind"] if skill is not None else None
        self.z = self.zk = None

    @property
    def latent_dim(self):
        """The latent that picks the variation: z_k for a skill, z otherwise."""
        if self.skill is not None:
            return self.zk_dim
        return self.G.z_dim

    def reset(self, rng, z=None, zk=None):
        self.z = z if z is not None else rng.standard_normal(self.G.z_dim)
        self.zk = zk if zk is not None else (rng.standard_normal(self.zk_dim) if self.zk_dim else None)

    def set_latent(self, v):
        if self.skill is not None:
            self.zk = v
        else:
            self.z = v

    @torch.no_grad()
    def __call__(self, state, splus):
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)[None]
        s = (t(state) - self.s_mean) / self.s_std
        s = s[:, None]  # [1, 1, sd]
        c = torch.tensor([self.c if self.c is not None else 0], device=self.dev)
        kw = {}
        if self.skill is not None:
            kw = dict(skill=self.skill, zk=t(self.zk) if self.zk is not None else None,
                      s_plus=t(splus) if self.kind == "modifier" else None)
        a = self.G(s, t(self.z), c, **kw)[0, 0]
        return (a * self.a_std + self.a_mean).cpu().numpy()


def rollout(env, policy, seed, exec_steps, zone=None):
    env.clear_zone()
    obs0 = env.reset(seed)
    if zone is not None:
        env.set_zone(zone[:-1], zone[-1])
    obs, ee = obs0, [env.ee_pos(obs0)]
    success = entered = False
    chunk = None
    for t in range(env.max_steps):
        if t % exec_steps == 0:
            chunk = policy(env.state(obs), env.splus())
        obs, info = env.step(chunk[t % exec_steps])
        ee.append(env.ee_pos(obs))
        entered |= info["in_zone"]
        if info["success"]:
            success = True
            break
    ee = np.array(ee)
    mode = env.classify_mode(ee, obs0)
    return dict(success=success, entered=entered, mode=int(mode), ee=ee)


def eval_seeds(cfg, n, salt=0):
    return [cfg.eval.seed_offset + salt * 100000 + i for i in range(n)]


def zone_seeds(env, cfg, n, salt):
    """Eval seeds with a keep-out zone placed on the expert's direct path."""
    out, s = [], cfg.eval.seed_offset + salt * 100000
    while len(out) < n and s < cfg.eval.seed_offset + salt * 100000 + 50 * n:
        rng = np.random.default_rng(s)
        z = place_zone(env, s, cfg.env.zone, rng)
        if z is not None:
            out.append((s, z))
        s += 1
    return out


def mode_stats(modes_succ, demo_modes):
    demo_set = sorted(set(int(m) for m in demo_modes))
    vals, cnt = np.unique(modes_succ, return_counts=True) if len(modes_succ) else ([], [])
    share = {int(v): int(c) for v, c in zip(vals, cnt)}
    covered = [m for m in demo_set if share.get(m, 0) > 0]
    return dict(mode_counts=share, demo_modes=demo_set,
                coverage=len(covered) / max(len(demo_set), 1))


def consistency(env, policy, cfg, rng, seeds, zones=None):
    """Fixed latent -> same mode? Mean over latents of (majority-mode share among successes)."""
    if policy.latent_dim == 0:
        return dict(consistency=None, note="no latent")
    k = cfg.eval.runs_per_z
    vals, i = [], 0
    for _ in range(cfg.eval.n_fixed_z):
        policy.reset(rng)
        lat = rng.standard_normal(policy.latent_dim)
        modes = []
        for j in range(k):
            seed = seeds[i % len(seeds)]
            zone = zones[i % len(zones)] if zones is not None else None
            i += 1
            policy.reset(rng)  # fresh z for everything else
            policy.set_latent(lat)
            r = rollout(env, policy, seed, cfg.chunk.exec_steps, zone)
            if r["success"] and r["mode"] >= 0:
                modes.append(r["mode"])
        if modes:
            vals.append(np.bincount(modes).max() / len(modes))
    return dict(consistency=float(np.mean(vals)) if vals else None, n_latents=len(vals))


def eval_task(env, policy, cfg, seeds, rng, demo_modes=None):
    res = [None] * len(seeds)
    for i, s in enumerate(seeds):
        policy.reset(rng)
        res[i] = rollout(env, policy, s, cfg.chunk.exec_steps)
    succ = [r for r in res if r["success"]]
    out = dict(success=len(succ) / len(res), n=len(res))
    if demo_modes is not None:
        out.update(mode_stats([r["mode"] for r in succ], demo_modes))
    return out


def eval_modifier(env, policy, base_policy, cfg, zs, rng, demo_modes):
    """Run the modifier and the base (add-on off, same seed and z) on zone episodes."""
    rows = []
    for seed, zone in zs:
        policy.reset(rng)
        r_on = rollout(env, policy, seed, cfg.chunk.exec_steps, zone)
        base_policy.reset(rng, z=policy.z)
        r_off = rollout(env, base_policy, seed, cfg.chunk.exec_steps, zone)
        n = min(len(r_on["ee"]), len(r_off["ee"]))
        rows.append(dict(
            success=r_on["success"], entered=r_on["entered"], mode=r_on["mode"],
            base_success=r_off["success"], base_entered=r_off["entered"],
            clearance=min_zone_clearance(r_on["ee"], zone),
            base_clearance=min_zone_clearance(r_off["ee"], zone),
            deviation=float(np.linalg.norm(r_on["ee"][:n] - r_off["ee"][:n], axis=1).mean()),
        ))
    m = lambda k: float(np.mean([r[k] for r in rows]))
    ok = [r for r in rows if r["success"] and not r["entered"]]
    out = dict(n=len(rows), success=m("success"), success_no_entry=len(ok) / len(rows),
               entry_rate=m("entered"), base_success=m("base_success"),
               base_entry_rate=m("base_entered"), clearance=m("clearance"),
               base_clearance=m("base_clearance"), deviation=m("deviation"))
    out.update(mode_stats([r["mode"] for r in ok], demo_modes))
    return out


def evaluate(path, cfg_override=None, n_runs=None, skip_old=False, do_consistency=True,
             overrides=None):
    dev = torch.device("cpu")
    ck = load_ckpt(path, dev)
    cfg = cfg_override or ck["cfg"]
    for o in overrides or []:  # key=value on top of the checkpoint's config
        k, v = parse_override(o)
        set_by_path(cfg, k, v)
    cfg = to_cfg(cfg)
    meta, G = ck["meta"], ck["G"].eval()
    stats = meta["stats"]
    n = n_runs or cfg.eval.n_runs
    rng = np.random.default_rng(12345 + int(meta.get("seed", 0)))
    out = dict(path=path, type=meta["type"])
    tasks = meta["tasks"]

    # old (base or previously learned) tasks, add-ons off
    old = tasks if meta["type"] in ("base", "skill") else tasks[:-1]
    if not skip_old:
        out["old_tasks"] = {}
        for ti, t in enumerate(old):
            env = make_env(cfg, t)
            out["old_tasks"][t] = eval_task(env, Policy(G, stats, dev, c=ti), cfg,
                                            eval_seeds(cfg, n, ti), rng)
            print(f"  old {t}: {out['old_tasks'][t]['success']:.2f}", flush=True)
        out["old_success_mean"] = float(np.mean([v["success"] for v in out["old_tasks"].values()]))

    if meta["type"] == "joint":
        t = tasks[-1]
        env = make_env(cfg, t)
        pol = Policy(G, stats, dev, c=len(tasks) - 1)
        demo = load_demos(cfg.data_dir, "new", t)
        out["new_task"] = {t: eval_task(env, pol, cfg, eval_seeds(cfg, n, 50), rng, demo["modes"])}
        if do_consistency:
            out["new_task"][t].update(consistency(env, pol, cfg, rng, eval_seeds(cfg, 1000, 60)))
    elif meta["type"] == "skill":
        sk = meta["skill"]
        if sk["kind"] == "task":
            t = sk["name"]
            env = make_env(cfg, t)
            pol = Policy(G, stats, dev, skill=t)
            demo = load_demos(cfg.data_dir, "new", t)
            out["new_task"] = {t: eval_task(env, pol, cfg, eval_seeds(cfg, n, 50), rng, demo["modes"])}
            if do_consistency:
                out["new_task"][t].update(consistency(env, pol, cfg, rng, eval_seeds(cfg, 1000, 60)))
        else:
            out["modifier"] = {}
            for t in sk["mod_tasks"]:
                ti = tasks.index(t)
                env = make_env(cfg, t)
                zs = zone_seeds(env, cfg, n, 70 + ti)
                pol = Policy(G, stats, dev, c=ti, skill=sk["name"])
                base = Policy(G, stats, dev, c=ti)
                demo = load_demos(cfg.data_dir, "modifier", t)
                r = eval_modifier(env, pol, base, cfg, zs, rng, demo["modes"])
                if do_consistency:
                    r.update(consistency(env, pol, cfg, rng, [s for s, _ in zs],
                                         [z for _, z in zs]))
                out["modifier"][t] = r
                print(f"  keep-out {t}: success_no_entry={r['success_no_entry']:.2f} "
                      f"(base entry {r['base_entry_rate']:.2f})", flush=True)
    return out
