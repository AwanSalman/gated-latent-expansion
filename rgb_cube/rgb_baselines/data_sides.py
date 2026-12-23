"""Which side of the keep-out zone do the Keepout training demonstrations pass on?

Replays every recorded action sequence of the Keepout recipe in the simulator (no rendering), with the
same scene reset and zone placement as rgb_cube.data, and classifies the carry exactly like
rgb_baselines.diversity:
    outer: further from the straight start-goal line than the zone
    inner: between the zone and the straight line, or across it
    python -m rgb_baselines.data_sides --recipe /path/to/keepout_recipe --out runs/baselines/data_sides.json
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ENV = None


def _init():
    global ENV
    import torch
    from cube_addons.env import make_env
    torch.set_num_threads(1)
    ENV = make_env(256)


def _job(job):
    import h5py
    from cube_addons.env import step_traced
    from cube_addons.geometry import axis_frame, CUBE_BOUND_RADIUS
    from cube_addons.probe import case, constraint
    from independent_composition.cube_diverse_demonstrations import independent_spec
    from independent_composition.observation_replay import restore_observation
    from rgb_baselines.diversity import side_and_profile
    recipe, shard, episode, source, seed = job
    env = ENV
    scene, style = case(env, seed)
    if source in (0, 1, 2):
        marking = independent_spec(scene, style, "keepout", seed)
        if episode.endswith("_1"):
            _, lateral, _, perpendicular, _ = axis_frame(scene["initial_cube"], scene["goal"], marking)
            marking[:2] -= 2 * lateral * perpendicular
        restore_observation(env, scene["initial_state"])
    else:
        marking = constraint(scene, style, "keepout", seed)
    with h5py.File(Path(recipe) / "actions.h5", "r") as saved:
        actions = saved[shard][episode]["actions"][:]
    trace = []
    for action in actions:
        _, path = step_traced(env, action)
        trace.append(np.asarray(path, dtype=np.float32)[-1].copy())
    side, mid = side_and_profile(trace, scene["initial_cube"], scene["goal"], marking)
    points = np.asarray(trace)
    clearance = float(np.min(np.linalg.norm(points - marking[:3], axis=1)) - marking[3] - CUBE_BOUND_RADIUS)
    _, zone_lateral, _, _, _ = axis_frame(scene["initial_cube"], scene["goal"], marking)
    return dict(source=source, seed=seed, episode=episode, side=side, mid_lateral_m=mid,
                zone_offset_m=abs(zone_lateral), zone_radius_m=float(marking[3]), clearance_m=clearance)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from rgb_cube.data import seed_of
    manifest = json.loads((args.recipe / "historical_manifest.json").read_text())
    shard_file = {row["shard"]: row["source_file"] for row in manifest["shards"]}
    jobs = [(str(args.recipe), e["shard"], e["episode"], e["source"], seed_of(shard_file[e["shard"]]))
            for e in manifest["episodes"]][:args.limit]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_init) as pool:
        rows = list(pool.map(_job, jobs, chunksize=4))
    summary = {}
    for name, keep in (("all", lambda r: True), ("teacher (sources 0-2)", lambda r: r["source"] in (0, 1, 2)),
                       ("policy rollouts (source 3)", lambda r: r["source"] == 3)):
        part = [r for r in rows if keep(r)]
        sides = Counter(r["side"] for r in part)
        mids = [r["mid_lateral_m"] for r in part if r["mid_lateral_m"] is not None]
        summary[name] = dict(episodes=len(part), sides=dict(sides),
                             outer_fraction=sides["outer"] / max(sides["outer"] + sides["inner"], 1),
                             mid_lateral_cm_mean=100 * float(np.mean(mids)) if mids else None,
                             mid_lateral_cm_std=100 * float(np.std(mids)) if mids else None,
                             clear_of_zone=sum(r["clearance_m"] >= 0 for r in part) / max(len(part), 1))
    by_scene = defaultdict(list)
    for r in rows:
        # One shard holds one scene seed; demos with the same seed and mirroring share scene and zone.
        mirrored = r["source"] in (0, 1, 2) and r["episode"].endswith("_1")
        by_scene[(r["seed"], mirrored, r["source"] == 3)].append(r["side"])
    repeated = [v for v in by_scene.values() if len(v) >= 2]
    summary["same scene and zone, >= 2 demos"] = dict(
        groups=len(repeated), with_both_sides=sum(len(set(v)) == 2 for v in repeated))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
