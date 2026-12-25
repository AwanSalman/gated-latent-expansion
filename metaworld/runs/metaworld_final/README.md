# Meta-World results (19 Dec 2026)

Final Meta-World runs for the paper. Each run directory holds the result
JSON/CSV/YAML files. Checkpoints are not stored here.

## Setup

- Meta-World v3 (metaworld 3.1.1). Base tasks: MT10.
- New tasks: hammer, push-wall, faucet-close, push-back.
- Keep-out modifier tasks: reach, door-open, button-press-topdown, drawer-close.
- 3 seeds (0, 1, 2). Config: `configs/metaworld.yaml`.
- Base fix. With the default settings the base reached only 26-32% MT10
  success: the discriminator overpowered the generator and the KL term grew.
  - We kept the GAN loss and added an R1 gradient penalty on the
    discriminator (new option `r1_gamma` in `gle/train.py`, default 0, so
    nothing else changes) together with a lower KL weight.
  - Final settings for all methods: `train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10`.
  - Chosen on seed 0, then confirmed on seeds 1 and 2. The same settings
    are used for every method.

## Main results (`metaworld_r1_skl01`, mean over 3 seeds and 4 new tasks)

| Method | New-task success | MT10 success right after each new skill (base 92.6%) | Coverage | Fixed-z consistency |
|---|---|---|---|---|
| Ours (gated adapter + new latent) | 67% | 92.6% | 0.92 | 0.85 |
| No z_k (`no_zk`, TAIL-like) | 76% | 92.6% | 0.88 | — |
| Replay | 70% | 93-96% | 1.00 | 0.83 |
| Scratch | 67% | n/a | 1.00 | 0.78 |
| Fine-tuning | 57% | 5-10% | 1.00 | 0.81 |

- Fine-tuning and replay learn the four tasks in sequence; "MT10" here means the
  ten base tasks only (per-step values and the earlier new tasks are in the
  top-level README).
- The keep-out modifier was not learned: the entry rate equals the base's
  for ours and `no_zk` (lam_keep 1, 0.3, 0.1 and 0 tried on seed 0).
- Demonstrations sweep (`metaworld_r1_skl01/seed*/sweep`), mean new-task
  success; the n=100 point reuses the main run:

| Demos | 10 | 25 | 50 | 100 |
|---|---|---|---|---|
| Ours | 0.52 | 0.61 | 0.62 | 0.67 |
| Scratch | 0.52 | 0.67 | 0.65 | 0.67 |

## Folders

- `metaworld_r1_skl01/`: final run (main table + demonstrations sweep).
  Per-model lines are in `server_scripts_and_summaries/summary_r2.txt` and
  `summary_r2_sweep.txt`.
- `metaworld_r1/`: first comparison run with skill KL 0.03. Ours reached
  only ~22% here because the skill latent posterior drifted (KL ~3.4).
- `sweep_base/`: base-model sweeps (KL weight, adversarial loss off, R1).
- `sweep_skill/`: seed-0 skill diagnostics (skill KL, latent weight, keep-out weight).
- `server_scripts_and_summaries/`: launch scripts and text summaries.
  - `phase_c2.sh` reproduces the final run.
  - `phase_sweep*.sh` reproduces the demonstrations sweep.
  - `base_modes.py` and `skill_diag.py` are the diagnostics.
