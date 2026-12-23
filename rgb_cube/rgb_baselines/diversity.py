"""Keepout diversity check: does the skill code change how the cube is carried around the keep-out zone?

Each model runs the first N frozen Keepout test scenes with K skill codes. The same K codes are used in
every scene, and the base code follows the benchmark's own per-scene draw. For every rollout we record
the cube path and, at the point of closest approach to the zone during the carry, on which side the cube
passes:
    outer: further from the straight start-goal line than the zone
    inner: between the zone and the straight line
Metrics (successful rollouts only):
    success         fraction of the N*K rollouts that satisfy the benchmark's success rule
    both_sides      among scenes with >= 2 successful codes, fraction where both sides occur
    lateral_spread  mean over those scenes of the std (cm) of the lateral offset at mid-carry across codes
    code_purity     mean over codes of max(p_outer, p_inner) across scenes (1 = the code fixes the side)

    python -m rgb_baselines.diversity --model ours=runs/baselines/ours_keepout/inference.pt \
        --model released=models/keepout.pt --scenes 64 --codes 8 --out runs/baselines/diversity/ours.json
A model may name its base as NAME=CKPT@BASE (default models/base.pt).

--task waypoint: the marker is one fixed point, so there is no side choice. Per scene with >= 2 successful
codes we report how different the carried paths are:
    path_distance_cm   mean pairwise distance between carry paths (xyz, resampled at 21 progress points)
    lateral_spread_cm  std of the lateral offset at mid-carry;  height_spread_cm  std of the height there
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

_AGENTS = {}
_TRACE = []


def _init(device, task="keepout"):
    import torch
    from rgb_cube import benchmark
    import cube_addons.env as cube_env
    torch.set_num_threads(1)
    benchmark.initialize(dict(task=task))
    original = cube_env.step_traced

    def traced(env, action):
        result, path = original(env, action)
        _TRACE.append(np.asarray(path, dtype=np.float32)[-1].copy())
        return result, path

    cube_env.step_traced = traced
    os.environ["DIVERSITY_DEVICE"] = device
    os.environ["DIVERSITY_TASK"] = task


def _agent(ckpt, base, base_z, code):
    import torch
    from visual_latent16.policy import Agent
    device = os.environ["DIVERSITY_DEVICE"]
    key = (ckpt, base)
    if key not in _AGENTS:
        task = os.environ.get("DIVERSITY_TASK", "keepout")
        _AGENTS[key] = Agent(base, case=task, base_z=base_z, private_z=code, device=device, **{task: ckpt})
    agent = _AGENTS[key]
    agent.bz = torch.as_tensor(base_z, dtype=torch.float32, device=device).reshape(1, 16)
    agent.code = torch.as_tensor(code, dtype=torch.float32, device=device).reshape(1, -1)
    agent.base_hidden = agent.skill_hidden = None
    return agent


def side_and_profile(trace, initial, goal, spec):
    path = np.asarray(trace)
    start, end, centre = np.asarray(initial)[:2], np.asarray(goal)[:2], np.asarray(spec)[:2]
    delta = end - start
    perp = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1e-9)
    zone_side = np.sign((centre - (start + end) / 2) @ perp) or 1.
    progress = (path[:, :2] - start) @ delta / max(delta @ delta, 1e-12)
    carried = (progress > .2) & (progress < .8) & (path[:, 2] > .08)
    if not carried.any():
        return None, None
    points = path[carried]
    nearest = points[np.argmin(np.linalg.norm(points[:, :2] - centre, axis=1))]
    side = "outer" if np.sign((nearest[:2] - centre) @ perp) * zone_side > 0 else "inner"
    lateral = (points[:, :2] - start) @ perp * zone_side
    order = np.argsort(progress[carried])
    mid = float(np.interp(.5, progress[carried][order], lateral[order]))
    return side, mid


def carry_profile(trace, initial, goal):
    """Carry path resampled at 21 progress points (xyz, m), or None if the cube was never carried."""
    path = np.asarray(trace)
    start, end = np.asarray(initial)[:2], np.asarray(goal)[:2]
    delta = end - start
    progress = (path[:, :2] - start) @ delta / max(delta @ delta, 1e-12)
    carried = (progress > .05) & (progress < .95) & (path[:, 2] > .08)
    if carried.sum() < 2:
        return None
    order = np.argsort(progress[carried])
    grid = np.linspace(max(.1, progress[carried].min()), min(.9, progress[carried].max()), 21)
    return np.stack([np.interp(grid, progress[carried][order], path[carried][order][:, d]) for d in range(3)], 1)


def _job(job):
    from rgb_cube import benchmark
    from cube_addons.probe import case, constraint
    from visual_cube.evaluate import episode
    name, ckpt, base, index, seed, k, base_z, code = job
    _, env, camera = benchmark.STATE
    scene, style = case(env, seed)
    initial, goal = scene["initial_cube"], scene["goal"]
    task = os.environ.get("DIVERSITY_TASK", "keepout")
    spec = constraint(scene, style, task, seed)
    agent = _agent(ckpt, base, np.asarray(base_z, np.float32), np.asarray(code, np.float32))
    _TRACE.clear()
    row = episode(env, camera, agent, initial, goal, spec=spec, skill=task)
    if task == "waypoint":
        profile = carry_profile(_TRACE, initial, goal)
        return dict(model=name, scene=index, reset_seed=seed, code=k, success=row["success"],
                    violated=row.get("violated"), profile=None if profile is None else profile.tolist(),
                    start=np.asarray(initial)[:2].tolist(), goal=np.asarray(goal)[:2].tolist())
    side, mid = side_and_profile(_TRACE, initial, goal, spec)
    return dict(model=name, scene=index, reset_seed=seed, code=k, success=row["success"],
                violated=row["violated"], side=side, mid_lateral_m=mid)


def summarize(rows, scenes, codes):
    ok = [r for r in rows if r["success"] and r["side"] is not None]
    per_scene = {}
    for r in ok:
        per_scene.setdefault(r["scene"], []).append(r)
    multi = [v for v in per_scene.values() if len(v) >= 2]
    both = [len({r["side"] for r in v}) == 2 for v in multi]
    spread = [100 * float(np.std([r["mid_lateral_m"] for r in v])) for v in multi]
    purity = []
    for k in range(codes):
        sides = [r["side"] for r in ok if r["code"] == k]
        if sides:
            p = sides.count("outer") / len(sides)
            purity.append(max(p, 1 - p))
    outer = sum(r["side"] == "outer" for r in ok) / max(len(ok), 1)
    return dict(rollouts=len(rows), success=sum(r["success"] for r in rows) / max(len(rows), 1),
                scenes_with_2plus_successes=len(multi), both_sides=float(np.mean(both)) if both else None,
                lateral_spread_cm=float(np.mean(spread)) if spread else None,
                code_purity=float(np.mean(purity)) if purity else None, outer_fraction=outer)


def summarize_waypoint(rows):
    ok = [r for r in rows if r["success"] and r["profile"] is not None]
    per_scene = {}
    for r in ok:
        per_scene.setdefault(r["scene"], []).append(r)
    multi = [v for v in per_scene.values() if len(v) >= 2]
    distance, lateral, height = [], [], []
    for v in multi:
        paths = [np.asarray(r["profile"]) for r in v]
        pairs = [np.linalg.norm(a - b, axis=1).mean() for i, a in enumerate(paths) for b in paths[i + 1:]]
        distance.append(100 * float(np.mean(pairs)))
        start, goal = np.asarray(v[0]["start"]), np.asarray(v[0]["goal"])
        delta = goal - start
        perp = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1e-9)
        lateral.append(100 * float(np.std([(p[10, :2] - start) @ perp for p in paths])))
        height.append(100 * float(np.std([p[10, 2] for p in paths])))
    mean = lambda x: float(np.mean(x)) if x else None
    return dict(rollouts=len(rows), success=sum(r["success"] for r in rows) / max(len(rows), 1),
                scenes_with_2plus_successes=len(multi), path_distance_cm=mean(distance),
                lateral_spread_cm=mean(lateral), height_spread_cm=mean(height))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="NAME=CKPT[@BASE]")
    parser.add_argument("--scenes", type=int, default=64)
    parser.add_argument("--codes", type=int, default=8)
    parser.add_argument("--code-seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=("keepout", "waypoint"), default="keepout")
    args = parser.parse_args()
    from rgb_cube.benchmark import cases
    protocol = cases()["cases"][args.task]
    seeds, latent_seed = protocol["reset_seeds"][:args.scenes], protocol["latent_seed"]
    codes = np.random.default_rng(args.code_seed).standard_normal((args.codes, 16)).astype(np.float32)
    jobs = []
    for spec in args.model:
        name, _, rest = spec.partition("=")
        ckpt, _, base = rest.partition("@")
        for index, seed in enumerate(seeds):
            rng = np.random.default_rng(np.random.SeedSequence([latent_seed, index, 0, 1616]))
            base_z = rng.standard_normal((2, 16)).astype(np.float32)[0]
            for k in range(args.codes):
                jobs.append((name, ckpt, base or "models/base.pt", index, seed, k, base_z.tolist(), codes[k].tolist()))
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(args.device, args.task)) as pool:
        rows = list(pool.map(_job, jobs, chunksize=1))
    result = {}
    for spec in args.model:
        name = spec.partition("=")[0]
        mine = [r for r in rows if r["model"] == name]
        result[name] = summarize_waypoint(mine) if args.task == "waypoint" else summarize(mine, args.scenes, args.codes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=result, scenes=args.scenes, codes=args.codes,
                                        code_seed=args.code_seed, task=args.task, rows=rows), indent=1))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
