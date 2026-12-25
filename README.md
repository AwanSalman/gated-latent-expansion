# Gated Latent Expansion for Trajectory GANs

Code for the CS485/585 (Deep Generative Networks, Bilkent University) term project paper
*Gated Latent Expansion for Trajectory GANs* by Osama Awad, Salman Awan, Hakan Muluk and
Akmuhammet Ashyralyyev.

A frozen multimodal trajectory GAN (observation + random code -> chunk of future actions) gains new
skills through per-skill adapters: low-rank weight updates and context-dependent style modulation on
every layer, plus the skill's own latent code and encoder. Every adapter term is multiplied by a binary
skill switch `g`. With `g = 0` the policy is the frozen base, bit for bit, so earlier skills cannot be
forgotten and no old data is stored.

All models (trajectory GAN, adapters and baselines) are implemented in **PyTorch** (`torch>=2.1`);
MuJoCo, Meta-World and gymnasium are used only as simulators.

## Layout

| Folder | Contents |
|---|---|
| [`metaworld/`](metaworld/) | Trajectory GAN, gated adapter, baselines (fine-tuning, replay, scratch, no-z_k/TAIL-like) and evaluation for the 2D toy task and state-based Meta-World (MT10 base, 4 new tasks, keep-out modifier). Copied from the group's DGN-Project repository, branch `metaworld-results`, commit `3cf66b2`. |
| [`rgb_cube/`](rgb_cube/) | RGB Cube experiments (two cameras, Waypoint and Keepout skills): our baselines, checkpoint selection, DoRM, diversity analysis and run scripts. Runs on top of [GanExpansion](https://github.com/hakanmuluk/GanExpansion) at commit `7e5c38e`; see [`rgb_cube/README.md`](rgb_cube/README.md). |

Checkpoints and datasets are not stored in this repository. Result summaries (JSON/CSV/TXT) are.

## Main results

Success rates (%). "Base after" is the success on the original task after the new skill is learned;
with the switch off our policy is the frozen base, so it keeps the base score exactly.

**Meta-World** (state inputs; mean over 3 seeds and the 4 new tasks; frozen base: 92.6% on the ten
MT10 tasks)

| Method | Uses old data | New task | MT10 after |
|---|---|---|---|
| Ours | no | 67.2 | 92.6 (exact) |
| No z_k (deterministic adapter) | no | 75.8 | 92.6 (exact) |
| Fine-tuning | no | 56.7 | 7.4 |
| Replay | yes | 69.8 | 94.9 |
| Scratch (new task only) | – | 67.3 | – |

Fine-tuning and replay learn the four tasks in sequence; "MT10 after" averages the ten base tasks
right after each new task.

**RGB Cube** (two cameras; 256 test cases; mean ± s.d. over 3 seeds at the step selected on validation
cases, † = one run at the final step; frozen base: 83.2%)

| Method | Uses old data | Waypoint | Keepout | Base after (Waypoint / Keepout) |
|---|---|---|---|---|
| Ours | no | 71.5 ± 7.1 | 68.6 ± 3.4 | 83.2 / 83.2 (exact) |
| No z_k | no | 72.0 ± 4.8 | 68.4 ± 2.7 | 83.2 / 83.2 (exact) |
| Fine-tuning | no | 57.0 ± 14.9 | 68.2 ± 3.5 | 57.7 / 9.6 |
| DoRM+ctx | no | 66.0 ± 6.9 | 57.6 ± 4.3 | 83.2 / 83.2 (exact) |
| Domain Expansion, source-free† | no | 53.5 | 75.4 | 38.3 / 33.6 |
| Replay | yes | 60.5 ± 15.9 | 68.0 ± 7.2 | 85.3 / 82.3 |
| Domain Expansion, full† | yes | 63.3 | 87.9 | 87.5 / 87.9 |

**Learning two skills in sequence** (RGB Cube, Waypoint then Keepout, seed 0): our two adapters keep
Waypoint at 78.1% and the base at 83.2% exactly; sequential fine-tuning drops them to 1.2% and 10.9%.

**Adapter ablation** (Waypoint, from the GanExpansion study, 3 seeds): full adapter 75.7 ± 2.7, without the
low-rank updates 67.8 ± 1.8, without the modulations 72.1 ± 1.5.

[`rgb_cube/results/SUMMARY.txt`](rgb_cube/results/SUMMARY.txt) lists **seed 0 only** (final step), so
its numbers differ from the 3-seed means above.

## Detailed results

### Meta-World, per new task

Success (%) on each new task, mean over 3 seeds, 50 test episodes per task and seed. Ours, No z_k and
Scratch train each task separately from the base. Fine-tuning and Replay learn the tasks in the order
shown; "right after" is the score just after learning that task, "after all four" the score at the end
of the sequence.

| New task | Ours | No z_k | Scratch | Fine-tuning, right after | Fine-tuning, after all four | Replay, right after | Replay, after all four |
|---|---|---|---|---|---|---|---|
| 1. hammer | 54.7 | 55.3 | 32.7 | 37.3 | 2.7 | 52.7 | 78.0 |
| 2. push-wall | 66.7 | 71.3 | 76.7 | 45.3 | 0.0 | 58.0 | 94.7 |
| 3. faucet-close | 80.7 | 97.3 | 90.7 | 72.0 | 10.0 | 99.3 | 94.7 |
| 4. push-back | 66.7 | 79.3 | 69.3 | 72.0 | 72.0 | 69.3 | 69.3 |
| **Mean** | **67.2** | **75.8** | **67.3** | **56.7** | **21.2** | **69.8** | **84.2** |

Success on the ten MT10 base tasks (frozen base: 92.6%) after each step of the sequence:

| After learning | hammer | push-wall | faucet-close | push-back |
|---|---|---|---|---|
| Ours, No z_k (switch off) | 92.6 | 92.6 | 92.6 | 92.6 |
| Fine-tuning | 4.6 | 8.2 | 6.9 | 9.9 |
| Replay | 94.2 | 93.2 | 96.1 | 96.2 |

Other Meta-World results:
- **Skill code.** A fixed code of ours repeats the same route in 85% of episodes (78–83% for the base
  code of the other methods). Successful episodes reach both demonstrated routes on most tasks
  (coverage 0.92 for ours, 0.88 for No z_k, 1.00 for the others).
- **Number of demonstrations** (10 / 25 / 50 / 100 per new task): ours 52 / 61 / 62 / 67%, scratch
  52 / 67 / 65 / 67%.
- **Keep-out modifier** (four base tasks, avoid a sphere on the usual path): not learned. Ours enters the
  zone in 19.0% of episodes and the base in 19.8%, for every keep-out weight we tried (0 to 1).
- **KL weight of the skill code.** With the base KL weight (0.03) the skill code's posterior drifted
  and ours reached only about 22% on the new tasks (`runs/metaworld_final/metaworld_r1/`); the skill
  KL weight 0.1 fixes this.

Per-model numbers: [`summary_r2.txt`](metaworld/runs/metaworld_final/server_scripts_and_summaries/summary_r2.txt);
details in [`metaworld/runs/metaworld_final/README.md`](metaworld/runs/metaworld_final/README.md).

### RGB Cube, final and selected steps

Success (%) on 256 test cases, mean ± s.d. over 3 seeds († one run). "Final": last training step;
"Selected": the step with the highest success on 128 separate validation cases. Domain Expansion uses
its final checkpoint.

| Method | Waypoint final | Waypoint selected | Keepout final | Keepout selected |
|---|---|---|---|---|
| Ours | 70.7 ± 7.1 | 71.5 ± 7.1 | 56.6 ± 10.6 | 68.6 ± 3.4 |
| No z_k | 70.1 ± 5.3 | 72.0 ± 4.8 | 60.3 ± 9.8 | 68.4 ± 2.7 |
| Fine-tuning | 57.0 ± 14.9 | 57.0 ± 14.9 | 67.8 ± 5.5 | 68.2 ± 3.5 |
| DoRM, as published† | 0.0 | 0.0 | 41.8 | 39.5 |
| DoRM+ctx (skill camera features added) | 65.2 ± 9.2 | 66.0 ± 6.9 | 50.8 ± 3.4 | 57.6 ± 4.3 |
| Domain Expansion, source-free† | 53.5 | – | 75.4 | – |
| Replay | 58.7 ± 13.8 | 60.5 ± 15.9 | 60.8 ± 13.5 | 68.0 ± 7.2 |
| Domain Expansion, full† | 63.3 | – | 87.9 | – |

Per-seed counts: [`results/seeds/SEEDS_SUMMARY.txt`](rgb_cube/results/seeds/SEEDS_SUMMARY.txt),
[`results/select/SELECT_SUMMARY.txt`](rgb_cube/results/select/SELECT_SUMMARY.txt) (Keepout),
[`results/wpsel/WPSEL_SUMMARY.txt`](rgb_cube/results/wpsel/WPSEL_SUMMARY.txt) (Waypoint),
[`results/dorm2/DORM2_SUMMARY.txt`](rgb_cube/results/dorm2/DORM2_SUMMARY.txt) (DoRM+ctx).

**Adapter rank on Keepout** (3 seeds): rank 32 gives 56.1% final and 68.1% selected, rank 64 (the
released setting) 56.6% and 68.6%.

**Learning two skills in sequence** (Waypoint, then Keepout; seed 0, final step):

| Method | Uses old data | Keepout | Waypoint after | Base after |
|---|---|---|---|---|
| Ours (two adapters) | no | 68.0 | 78.1 (exact) | 83.2 (exact) |
| Sequential fine-tuning | no | 68.4 | 1.2 | 10.9 |
| Sequential replay | yes | 81.2 | 74.6 | 88.7 |

### RGB Cube, does the skill code change the behaviour?

Keepout, seed 0: 64 test scenes × 8 skill codes. "Both sides": scenes where different codes pass the zone
on different sides (training demonstrations: 96% of scenes). "Spread": how far apart the cube paths of
different codes are.

| Model | Success (%) | Both sides | Spread (cm) |
|---|---|---|---|
| Ours | 68.0 | 9% | 0.95 |
| No z_k | 71.5 | 0% | 0 |
| Fine-tuning | 66.8 | 42% | 3.9 |
| Ours + diversity loss, weight 1 | 60.2 | 0% | 0.70 |
| Ours + diversity loss, weight 3 | 24.6 | 22% | 1.7 |

- In the Keepout demonstrations 43% of paths take a wide detour around the zone (50% of the scripted
  ones); only 11% of our adapter's successful paths do (fine-tuning: 19%).
- On Waypoint, changing the code moves the cube path by about 0.5 cm for every method.
- Raising the latent-recovery weight 4× or 10× and adding free bits on the KL did not add variety.

Results: [`results/diversity/`](rgb_cube/results/diversity/), [`div/`](rgb_cube/results/div/),
[`div64/`](rgb_cube/results/div64/), [`divabl/`](rgb_cube/results/divabl/),
[`latent_sweep/`](rgb_cube/results/latent_sweep/), demonstration sides in
[`data_sides_keepout.json`](rgb_cube/results/data_sides_keepout.json).

## Reproduce one result

### Meta-World: one new skill

From [`metaworld/`](metaworld/) (Python 3.10–3.13, `pip install -r requirements.txt`):

```bash
SET="train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10"
python scripts/collect_data.py --config configs/metaworld.yaml          # scripted demonstrations
python scripts/train.py base  --config configs/metaworld.yaml --seed 0 \
       --out runs/mw/seed0/base --set $SET
python scripts/train.py skill --config configs/metaworld.yaml --seed 0 --method ours --name hammer \
       --base runs/mw/seed0/base/model.pt --out runs/mw/seed0/ours/hammer --set $SET
python scripts/eval.py runs/mw/seed0/ours/hammer/model.pt   # new task + MT10 with the switch off
python tests/test_gating.py                                 # switch off == base, bit for bit
```

`--method` also takes `no_zk`, `finetune`, `replay` and `scratch`. The whole protocol (3 seeds, all
methods, the sequence and the keep-out modifier) is `scripts/run_experiments.py --config
configs/metaworld.yaml --set $SET`; our exact launcher is
[`phase_c2.sh`](metaworld/runs/metaworld_final/server_scripts_and_summaries/phase_c2.sh).

### RGB Cube: one skill

Set up GanExpansion with our patch as in [`rgb_cube/README.md`](rgb_cube/README.md), then:

```bash
export PYTHONPATH=$PWD/preload:$PWD MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
.venv/bin/python -m rgb_baselines.train --method ours --task waypoint --data data/waypoint \
    --base models/base.pt --out runs/ours_waypoint --device cuda --batch 8
.venv/bin/python -m rgb_cube.benchmark evaluate --task waypoint --base models/base.pt \
    --checkpoint runs/ours_waypoint/inference.pt --device cuda --workers 14 --out runs/eval/ours_waypoint
```

`--method` also takes `tail` (No z_k), `finetune`, `replay` and `dorm`; `--seed` sets the training seed
(we used 44/1044/2044 for Waypoint and 43/1043/2043 for Keepout). Training is deterministic for a given
seed.

### Time and hardware

We used a server with two NVIDIA RTX 6000 Ada GPUs and 48 CPU cores.

| Job | Time |
|---|---|
| Meta-World base (20k updates) | about 5 min |
| Meta-World skill (10k updates) | 1.5–3 min (scratch, 20k updates: about 5 min) |
| RGB Cube training run (3,000 / 4,500 updates) | 30–50 min, with four runs sharing one GPU |
| RGB Cube evaluation (256 test cases) | about 8 min with 14 CPU workers |

Meta-World times are from the training logs (`train_log.jsonl`, field `time_s`); RGB Cube times from
[`results/seeds/run_seeds.log`](rgb_cube/results/seeds/run_seeds.log).

## Where each result in the paper comes from

| Result | Code | Results |
|---|---|---|
| Meta-World table and sequence figure | `metaworld/scripts/run_experiments.py`, `metaworld/configs/metaworld.yaml` with the overrides in `metaworld/runs/metaworld_final/README.md` | `metaworld/runs/metaworld_final/metaworld_r1_skl01/` (per-model `results.json`), `.../server_scripts_and_summaries/summary_r2.txt` |
| RGB Cube main comparison, "Final" (ours, no-z_k, fine-tuning, replay) | `rgb_cube/rgb_baselines/train.py`; `scripts/run_baselines2.sh`, `run_replay.sh` (seed 0), `run_seeds.sh` (seeds 1-2) | `rgb_cube/results/eval/`, `results/seeds/` |
| RGB Cube main comparison, Keepout "Selected" | `rgb_baselines/develop.py`, `rgb_baselines/select_ckpt.py` | `rgb_cube/results/select/` |
| RGB Cube main comparison, Waypoint "Selected" | `scripts/run_wpsel.sh`, `rgb_baselines/wpsel.py` | `rgb_cube/results/wpsel/WPSEL_SUMMARY.txt` |
| DoRM and DoRM+ctx | `patches/dorm_patch.py`; `scripts/run_dorm.sh`, `run_dorm2.sh`, `run_dorm2b.sh`, `run_dorm_eval.sh` | `rgb_cube/results/dorm/`, `results/dorm2/` |
| Domain Expansion (main comparison) | Hakan's implementation in GanExpansion (`baselines/domain_expansion`), evaluated with our renderer in `scripts/run_seeds.sh` | `rgb_cube/results/domain_expansion/` |
| Waypoint then Keepout (sequence) | `scripts/run_baselines2.sh` (sequential fine-tuning), `scripts/run_seqreplay.sh` | `rgb_cube/results/seq_keepout/`, `results/seqreplay_keepout/` |
| Six-skill study, adapter ablation and rank sweep, base/adapter code sensitivity | Hakan's GanExpansion studies (`baselines/classical/`, `waypoint_ablations/`, `latent_analysis/`) | GanExpansion `baselines/classical/results/`, `waypoint_ablations/results/`, `latent_analysis/results/` |
| Skill-code diversity (both sides, spread, diversity loss) and the mid-path offset histogram | `rgb_baselines/diversity.py`, `rgb_baselines/data_sides.py`, `patches/diversity_patch.py`; `scripts/run_diversity.sh`, `run_div.sh`, `run_div64.sh`, `run_divabl.sh`, `run_wpdiv.sh`, `run_latent_sweep.sh` | `rgb_cube/results/diversity/`, `div/`, `div64/`, `divabl/`, `latent_sweep/`, `data_sides_keepout.json` |
| Adapter rank 32 vs. 64 (Keepout) | `scripts/run_rank.sh` | `rgb_cube/results/rank/`, `results/select/` |
| Success and failure episodes (figure) | `rgb_cube/tools/render_cases.py` (re-runs single test episodes and saves camera frames) | frames are re-rendered, not stored |
| Keepout cube paths seen from above (figure) | `rgb_cube/tools/keepout_paths.py` (records full cube paths for the 8 skill codes of chosen scenes) | paths are re-computed, not stored |
