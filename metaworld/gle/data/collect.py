"""Scripted-expert demo collection with labeled modes.

kind = base | new        demos of a task, via-point left/right (+ optional height) of the path
kind = modifier          a keep-out zone on the expert's direct path; the via-point goes
                         around the zone on a random side; demos entering the zone are dropped
Only successful demos are kept. Each file: data_dir/<kind>/<task>.npz
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..envs import make_env
from ..envs.common import ViaExpert, direct_path, make_via, place_zone, run_policy


def task_seed_base(cfg, task: str, kind: str) -> int:
    """Disjoint seed range per (task, kind) for training data."""
    h = sum((i + 1) * ord(ch) for i, ch in enumerate(f"{kind}/{task}")) % 9973
    return cfg.data.seed_offset + h * 10000


def collect_task(cfg, task: str, kind: str, n: int, verbose=True):
    env = make_env(cfg, task)
    vcfg = cfg.env.via
    n_h = int(vcfg.get("n_height_modes", 1))
    heights = list(vcfg.get("heights", [0.0]))
    eps = []
    seed = task_seed_base(cfg, task, kind)
    attempts, fails = 0, {"no_zone": 0, "fail": 0, "entered": 0, "mode": 0}
    t0 = time.time()
    while len(eps) < n and attempts < n * cfg.data.max_attempt_factor:
        attempts += 1
        seed += 1
        rng = np.random.default_rng(seed + 7)
        side = int(rng.choice([-1, 1]))
        h_idx = int(rng.integers(n_h)) if kind != "modifier" else 0
        zone, path = None, None
        if env.uses_via or kind == "modifier":
            zc = cfg.env.zone
            info = direct_path(env, seed, zc.get("approach_only", True), zc.approach_tol)
            if not info[0]:
                fails["fail"] += 1
                continue
            path = info[2]
            if kind == "modifier":
                zone = place_zone(env, seed, zc, rng, path_info=info)
                if zone is None:
                    fails["no_zone"] += 1
                    continue
        env.clear_zone()
        obs0 = env.reset(seed)
        if zone is not None:
            env.set_zone(zone[:-1], zone[-1])
        env.expert_side = side
        via = make_via(env, obs0, side, heights[h_idx], vcfg, rng, zone, path) \
            if env.uses_via else None
        expert = ViaExpert(env, via, vcfg.reach_tol, vcfg.max_steps, cfg.data.expert_noise, rng)
        roll = run_policy(env, expert, obs0, env.max_steps,
                          stop_after_success=cfg.data.post_success_steps)
        if not roll["success"]:
            fails["fail"] += 1
            continue
        if zone is not None and roll["entered_zone"]:
            fails["entered"] += 1
            continue
        mode = env.classify_mode(roll["ee"], obs0)
        intended = env.side_to_mode(side) if (zone is not None or n_h == 1) \
            else env.side_to_mode(side, h_idx)
        if cfg.data.require_mode_match and mode != intended:
            fails["mode"] += 1
            continue
        eps.append(dict(
            states=np.stack([env.state(o) for o in roll["obs"]]).astype(np.float32),
            actions=roll["actions"].astype(np.float32),
            ee=roll["ee"].astype(np.float32),
            splus=env.splus(),
            mode=mode, intended=intended, seed=seed,
        ))
    if verbose:
        print(f"[collect] {kind}/{task}: {len(eps)}/{n} demos, {attempts} attempts, "
              f"rejects={fails}, {time.time() - t0:.1f}s", flush=True)
    return eps, dict(attempts=attempts, rejects=fails)


def save_episodes(eps, path, task, kind, env_info):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L = np.array([len(e["actions"]) for e in eps])
    T = int(L.max())
    sd, ad, pd = eps[0]["states"].shape[1], eps[0]["actions"].shape[1], eps[0]["ee"].shape[1]
    S = np.zeros((len(eps), T, sd), np.float32)
    A = np.zeros((len(eps), T, ad), np.float32)
    EE = np.zeros((len(eps), T + 1, pd), np.float32)
    for i, e in enumerate(eps):
        n = len(e["actions"])
        S[i, :n], A[i, :n], EE[i, :n + 1] = e["states"], e["actions"], e["ee"]
    np.savez_compressed(
        path, states=S, actions=A, ee=EE, lengths=L,
        splus=np.stack([e["splus"] for e in eps]),
        modes=np.array([e["mode"] for e in eps]),
        intended=np.array([e["intended"] for e in eps]),
        seeds=np.array([e["seed"] for e in eps]),
        task=task, kind=kind,
        pad_last_dims=np.array(env_info["pad_last_dims"], dtype=np.int64),
    )


def collect_all(cfg, which=("base", "new", "modifier"), tasks=None):
    stats = {}
    jobs = []
    if "base" in which:
        jobs += [(t, "base", cfg.data.n_base) for t in cfg.tasks.base]
    if "new" in which:
        jobs += [(t, "new", cfg.data.n_new) for t in cfg.tasks.new]
    if "modifier" in which:
        jobs += [(t, "modifier", cfg.data.n_modifier) for t in cfg.tasks.modifier.base_tasks]
    for task, kind, n in jobs:
        if tasks and task not in tasks:
            continue
        eps, st = collect_task(cfg, task, kind, n)
        if not eps:
            print(f"[collect] WARNING: no demos for {kind}/{task}")
            continue
        env = make_env(cfg, task)
        save_episodes(eps, os.path.join(cfg.data_dir, kind, f"{task}.npz"), task, kind,
                      {"pad_last_dims": list(env.pad_last_dims)})
        modes, counts = np.unique([e["mode"] for e in eps], return_counts=True)
        st["n"] = len(eps)
        st["mode_counts"] = {int(m): int(c) for m, c in zip(modes, counts)}
        st["mean_len"] = float(np.mean([len(e["actions"]) for e in eps]))
        stats[f"{kind}/{task}"] = st
    return stats
