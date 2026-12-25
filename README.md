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

**Meta-World** (state inputs; mean over 3 seeds and the 4 new tasks; frozen base: 92.6% on MT10)

| Method | Uses old data | New task | MT10 after |
|---|---|---|---|
| Ours | no | 67.2 | 92.6 (exact) |
| No z_k (deterministic adapter) | no | 75.8 | 92.6 (exact) |
| Fine-tuning | no | 56.6 | 6.6 |
| Replay | yes | 69.8 | 93.7 |
| Scratch (new task only) | – | 67.3 | – |

**RGB Cube** (two cameras; 256 test cases; mean ± s.d. over 3 seeds at the step selected on validation
cases, † = one run at the final step; frozen base: 83.2%)

| Method | Uses old data | Waypoint | Keepout | Base after (Waypoint / Keepout) |
|---|---|---|---|---|
| Ours | no | 71.5 ± 7.1 | 68.6 ± 3.4 | 83.2 / 83.2 (exact) |
| No z_k | no | 72.0 ± 4.8 | 68.4 ± 2.7 | 83.2 / 83.2 (exact) |
| Fine-tuning | no | 57.0 ± 14.9 | 68.2 ± 3.6 | 57.7 / 9.6 |
| DoRM+ctx | no | 66.0 ± 6.9 | 57.5 ± 4.3 | 83.2 / 83.2 (exact) |
| Domain Expansion, source-free† | no | 53.5 | 75.4 | 38.3 / 33.6 |
| Replay | yes | 60.5 ± 15.9 | 68.0 ± 7.2 | 85.3 / 82.3 |
| Domain Expansion, full† | yes | 63.3 | 87.9 | 87.5 / 87.9 |

**Learning two skills in sequence** (RGB Cube, Waypoint then Keepout, seed 0): our two adapters keep
Waypoint at 78.1% and the base at 83.2% exactly; sequential fine-tuning drops them to 1.2% and 10.9%.

**Adapter ablation** (Waypoint, from the GanExpansion study, 3 seeds): full adapter 75.7 ± 2.7, without the
low-rank updates 67.8 ± 1.8, without the modulations 72.1 ± 1.5.

The full tables, with final-step scores and every baseline, are in the paper.
[`rgb_cube/results/SUMMARY.txt`](rgb_cube/results/SUMMARY.txt) lists **seed 0 only** (final step), so
its numbers differ from the 3-seed means above.

## Where each result in the paper comes from

| Paper | Code | Results |
|---|---|---|
| Table I (Meta-World) | `metaworld/scripts/run_experiments.py`, `metaworld/configs/metaworld.yaml` with the overrides in `metaworld/runs/metaworld_final/README.md` | `metaworld/runs/metaworld_final/metaworld_r1_skl01/`, `.../server_scripts_and_summaries/summary_r2.txt` |
| Table II, "Final" (ours, no-z_k, fine-tuning, replay) | `rgb_cube/rgb_baselines/train.py`; `scripts/run_baselines2.sh`, `run_replay.sh` (seed 0), `run_seeds.sh` (seeds 1-2) | `rgb_cube/results/eval/`, `results/seeds/` |
| Table II, Keepout "Selected" | `rgb_baselines/develop.py`, `rgb_baselines/select_ckpt.py` | `rgb_cube/results/select/` |
| Table II, Waypoint "Selected" | `scripts/run_wpsel.sh`, `rgb_baselines/wpsel.py` | `rgb_cube/results/wpsel/WPSEL_SUMMARY.txt` |
| Table II, DoRM and DoRM+ctx | `patches/dorm_patch.py`; `scripts/run_dorm.sh`, `run_dorm2.sh`, `run_dorm2b.sh`, `run_dorm_eval.sh` | `rgb_cube/results/dorm/`, `results/dorm2/` |
| Table II, Domain Expansion | Hakan's implementation in GanExpansion (`baselines/domain_expansion`), evaluated with our renderer in `scripts/run_seeds.sh` | `rgb_cube/results/domain_expansion/` |
| Table III (Waypoint then Keepout) | `scripts/run_baselines2.sh` (sequential fine-tuning), `scripts/run_seqreplay.sh` | `rgb_cube/results/seq_keepout/`, `results/seqreplay_keepout/` |
| Table IV (adapter ablation, rank sweep) and the release's latent analysis | Hakan's GanExpansion study (`waypoint_ablations/`, `latent_analysis/`) | GanExpansion `waypoint_ablations/results/`, `latent_analysis/` |
| Table V and the latent analysis | `rgb_baselines/diversity.py`, `patches/diversity_patch.py`; `scripts/run_diversity.sh`, `run_div.sh`, `run_div64.sh`, `run_divabl.sh`, `run_wpdiv.sh`, `run_latent_sweep.sh` | `rgb_cube/results/diversity/`, `div/`, `div64/`, `divabl/`, `latent_sweep/` |
| Adapter rank 32 vs. 64 (Keepout) | `scripts/run_rank.sh` | `rgb_cube/results/rank/`, `results/select/` |
| Fig. 4 (success and failure episodes) | `rgb_cube/tools/render_cases.py` (re-runs single test episodes and saves camera frames) | frames are re-rendered, not stored |
| Fig. 5 (Keepout cube paths) | `rgb_cube/tools/keepout_paths.py` (records full cube paths for the 8 skill codes of chosen scenes) | paths are re-computed, not stored |

## Quick start

Meta-World and the toy task: see [`metaworld/README.md`](metaworld/README.md)
(`python tests/test_gating.py` checks that the switched-off adapter equals the base bit for bit).

RGB Cube: see [`rgb_cube/README.md`](rgb_cube/README.md).
