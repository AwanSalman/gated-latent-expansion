"""Record full cube paths for the 8 skill codes of chosen Keepout scenes (for the paper's path figure).

Same scenes, codes, base codes and episode code as rgb_baselines.diversity; adds the full cube trace.
    python tools/keepout_paths.py OUT.json SCENE[,SCENE...] NAME=CKPT [NAME=CKPT ...]
"""
import json
import sys

import numpy as np


def main():
    from rgb_baselines import diversity as D
    from rgb_cube import benchmark
    from rgb_cube.benchmark import cases
    from cube_addons.probe import case, constraint
    from visual_cube.evaluate import episode

    out, scenes, models = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3:]
    protocol = cases()["cases"]["keepout"]
    codes = np.random.default_rng(2026).standard_normal((8, 16)).astype(np.float32)
    D._init("cuda", "keepout")
    _, env, camera = benchmark.STATE
    rows = []
    for spec in models:
        name, ckpt = spec.split("=")
        for index in scenes:
            seed = protocol["reset_seeds"][index]
            rng = np.random.default_rng(np.random.SeedSequence([protocol["latent_seed"], index, 0, 1616]))
            base_z = rng.standard_normal((2, 16)).astype(np.float32)[0]
            for k in range(8):
                scene, style = case(env, seed)
                initial, goal = scene["initial_cube"], scene["goal"]
                zone = constraint(scene, style, "keepout", seed)
                agent = D._agent(ckpt, "models/base.pt", base_z, codes[k])
                D._TRACE.clear()
                row = episode(env, camera, agent, initial, goal, spec=zone, skill="keepout")
                side, _ = D.side_and_profile(D._TRACE, initial, goal, zone)
                rows.append(dict(model=name, scene=index, code=k, success=row["success"], violated=row["violated"],
                                 side=side, path=np.asarray(D._TRACE).tolist(), start=np.asarray(initial).tolist(),
                                 goal=np.asarray(goal).tolist(), zone=np.asarray(zone).tolist()))
                print(name, index, k, row["success"], side, flush=True)
    json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    main()
