# RGB Cube experiments

All code is PyTorch. These files extend [GanExpansion](https://github.com/hakanmuluk/GanExpansion) (Hakan Muluk), which
provides the RGB Cube benchmark, the renderer, the frozen base policy (`models/base.pt`), the gated
adapter (`visual_latent16/adapters.py`) and the Domain Expansion baseline. This folder adds the
baselines and analyses used in the paper.

## Contents

| Path | What it is |
|---|---|
| `rgb_baselines/` | Python package. `train.py` trains one skill with the released recipe for every method (`ours`, `tail` = no z_k, `finetune`, `replay`, `dorm`); `develop.py` scores checkpoints on development resets (disjoint from the test panels); `select_ckpt.py` (Keepout) and `wpsel.py` (Waypoint) do checkpoint selection; `diversity.py` measures whether the skill code changes the behaviour; `export_base.py` and `policy.py` evaluate the base task after fine-tuning or replay; `data_sides.py` counts which side of the zone the Keepout demonstrations pass. |
| `patches/ganexpansion_7e5c38e.diff` | All our edits to GanExpansion, as one `git diff` against commit `7e5c38e`: the DoRM mode in the adapter, the optional diversity term in the trainer, and an option to accept a non-NVIDIA renderer. |
| `patches/dorm_patch.py`, `patches/diversity_patch.py` | The scripts that made the DoRM and diversity edits (already included in the diff above; kept for reference). |
| `preload/sitecustomize.py` | Imports triton before Mesa GL loads; without it the renderer segfaults on our server. |
| `scripts/` | The exact shell scripts used for each experiment (see the table in the top-level README). |
| `tools/dorm_check.py` | Sanity check for the DoRM mode. |
| `tools/render_cases.py` | Re-runs single test episodes (same reset seeds and codes as the evaluation, outcome checked against the records) and saves the camera frames for the paper's figure of success and failure episodes. |
| `tools/keepout_paths.py` | Records the full cube path for 8 skill codes in chosen Keepout scenes, for the paper's top-down cube-path figure. |
| `results/` | Summaries of every evaluation (per-episode `records.json` files left out). |
| `docs/` | Method overview figure (TikZ source and PDF). |

## Setup

```bash
git clone https://github.com/hakanmuluk/GanExpansion.git dgn_rgb
cd dgn_rgb && git checkout 7e5c38e
# Follow GanExpansion's README "Set up and download assets" (Python/CUDA environment in .venv,
# released checkpoints including models/base.pt).
git apply /path/to/gated-latent-expansion/rgb_cube/patches/ganexpansion_7e5c38e.diff
cp -r /path/to/gated-latent-expansion/rgb_cube/{rgb_baselines,preload,tools} .
cp /path/to/gated-latent-expansion/rgb_cube/scripts/*.sh .

export PYTHONPATH=$PWD/preload:$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
bash gen_data.sh        # renders the Waypoint and Keepout training data into data/
bash gen_base.sh        # renders the base-task data (needed by replay); ALLOW_SOFTWARE_GL=1 for non-NVIDIA EGL
bash smoke_baselines.sh # tiny training runs and 4-case evaluations of every method
```

One skill, for example our adapter on Waypoint with the released budget:

```bash
.venv/bin/python -m rgb_baselines.train --method ours --task waypoint --data data/waypoint \
    --base models/base.pt --out runs/ours_waypoint --batch 8
```

## Notes

- Recipe (all methods): Waypoint 3,000 updates, seed 44, LoRA rank 32; Keepout 4,500 updates, seed 43,
  rank 64; learning rate 5e-5, batch 8, preservation weight 0.1. Extra seeds add 1000 and 2000.
- Training is deterministic: re-running a script reproduces its checkpoints bit for bit.
- Test panels: 256 held-out resets per task. Development resets: 128 per task, Waypoint 64101101+,
  Keepout 64102101+. Selection takes the step with the highest development success; ties go to the
  later step.
- The scripts were written for our server: they `cd ~/dgn_rgb`, and `gate.sh` and
  `rgb_baselines/select_ckpt.py` call `/home/salman/dgn_metaworld/.venv/bin/python`. Change these paths
  to your own. Thread and GPU limits in the scripts reflect our shared-server rules.
