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
