"""Re-run single RGB Cube test episodes and save the camera frames for paper figures.

Uses the benchmark's own reset seeds, latent draws and policies (rgb_cube.benchmark.run), so every
episode is the same one scored in the evaluation; the success flags are compared with the records.
A second, 480-pixel camera renders the same scene for print; rendering never changes the simulation.

    python tools/render_cases.py figs/frames JOB.json [JOB.json ...]
    JOB.json: {"name": ..., "task": "base|waypoint|keepout", "index": 0-255,
               "checkpoint": optional, "policy": optional, "base": "models/base.pt"}
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    from rgb_cube import benchmark as B
    from visual_cube.render import Cameras

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    protocol = B.cases()
    for path in sys.argv[2:]:
        job = json.loads(Path(path).read_text())
        case = protocol["cases"][job["task"]]
        options = dict(task=job["task"], base=job.get("base", "models/base.pt"),
                       checkpoint=job.get("checkpoint"), policy=job.get("policy"),
                       device="cuda", workers=1, limit=256, latent_seed=case["latent_seed"])
        B.initialize(options)
        try:
            _, env, camera = B.STATE
            hires = Cameras(env, 480, single_sample=True)
            frames = {"policy": [], "print": []}
            observe = camera.observe

            def recording(skill=None, spec=None):
                image = observe(skill, spec)
                # The policy sees the unmarked views and, for a skill, the marked views; keep the
                # marked ones for skills (they show the waypoint / keep-out region).
                if (job["task"] == "base") == (skill is None):
                    visual = env._model.vis.global_  # the scene's offscreen buffer is smaller than 480
                    visual.offwidth, visual.offheight = max(visual.offwidth, 480), max(visual.offheight, 480)
                    frames["policy"].append(image)
                    frames["print"].append(hires.observe(skill, spec))
                return image

            camera.observe = recording
            index = job["index"]
            row = B.run((index, case["reset_seeds"][index]))
            hires.close()
        finally:
            B.close_state()
        np.savez_compressed(out / f"{job['name']}.npz", policy=np.stack(frames["policy"]),
                            print=np.stack(frames["print"]))
        (out / f"{job['name']}.json").write_text(json.dumps(dict(job=job, row=row), indent=2))
        print(job["name"], "success", row["success"], "frames", len(frames["print"]), flush=True)


if __name__ == "__main__":
    main()
