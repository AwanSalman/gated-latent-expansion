# Implementation decisions

The proposal leaves these points open. Each one is a config key (in `configs/`), so it
can be changed without editing code. **Bold** = the current default.

## Task split
| | Toy | Meta-World |
|---|---|---|
| Base tasks | reach, push | MT10 (10 tasks) |
| New tasks | circle | hammer, push-wall, faucet-close, push-back (none are in MT10) |
| Keep-out modifier on | reach, push | reach, door-open, button-press-topdown, drawer-close |

- The proposal's "open drawer" example is dropped: drawer-open is already an MT10 task.
- Meta-World keep-out tasks: the proposal says "four base tasks". `push` and `pick-place` were
  tried, but the object starts only a few cm from the gripper, so a zone rarely fits on the
  path. (`tasks.modifier.base_tasks`)

## Data
- **Modes**: a via-point on the expert's direct path, shifted left or right by a random
  amount. The scripted expert takes over after it. That gives 2 modes per task.
  `env.via.n_height_modes: 2` adds low/high via-points, for 4 modes.
- **Mode labels**: computed from the path itself, by which side of the straight
  start→target line it bulges to. The same classifier labels evaluation rollouts. Demos
  whose path does not show the intended side are dropped (`data.require_mode_match`).
- **Keep-out zone**: a sphere (or disc in the toy) placed on the approach part of the
  expert's direct path. Modifier demos go around it on a random side via 3 via-points.
  Demos that enter the zone are dropped. s+ = zone center and radius.
- **Meta-World state**: **`positions`** (13-D: hand, gripper, object 1/2 positions, goal),
  `current` (21-D) or `full` (39-D). The goal is observable. (`env.state_layout`)
- Expert action noise: **0.05** (Meta-World), **0.1** (toy). (`data.expert_noise`)
- Only successful demos are kept. Recording stops 8 steps after success.

## Action chunk ("smooth curve")
- **Cubic B-spline with 6 control points** per action dimension, decoded to 16 steps by a
  fixed basis matrix. Smooth by construction, and the losses are on the decoded 16 steps.
  `model.head.type: raw` outputs all 16 steps directly.
- Past the episode end, chunks are padded with zero motion. The gripper keeps its last value.
- Execute **8**, replan (`chunk.exec_steps`).

## Model
- Generator: MLP. Each layer is Linear → LayerNorm → `h*(1+scale)+shift` → SiLU, with
  (scale, shift) = A_l(w, s). The mapping network is w = f(z, c).
  Defaults: z **8**, w **64**, hidden **256**, **4** layers.
- Encoder E: reads all (s_t, chunk_t) of an episode and mean-pools them to (μ, log σ²).
- Discriminator: **per chunk**, D(s, chunk, c).
- Losses: ℓ1 reconstruction and latent recovery, KL, non-saturating GAN loss.
  - Latent recovery trains G only, as in BicycleGAN.
  - Weights: rec **10**, lat **0.5**, KL **0.01**, adv **0.1**.
    The paper's Meta-World runs override KL (0.03 base, 0.1 skills) and add an R1 penalty
    (`r1_gamma` 10); see `runs/metaworld_final/README.md`.
    With adv 1.0 the toy base model collapsed: D won and success dropped to 0 by 4k steps.
  - `lam_adv: 0` is the proposal's fallback (no GAN loss).
- L_lat uses the **demo states** (open loop), not simulator rollouts.

## Add-on (skill k)
- LoRA rank **8** on the input, block and output linears (`skill.lora_targets`), plus
  A^k_l(w_k, s, s+) and M_k. All output layers start at zero.
- `z_k` dim **4**. `skill.zk_dim: 0` is the TAIL-like ablation (`no_zk`).
- New task: w = average base style (mean of f(z, c) over random z and all base c).
- Modifier: one skill shared by all keep-out tasks.
  - Its base z comes from the frozen base encoder for demos, and is random for the
    cLR branch.
  - E_k and D_k also see s+. D_k's s+ input starts at zero, so D_k starts equal to D.
  - L_keep is applied on random (z, z_k) at demo states, with weight **1**.
- With g_k = 0 the add-on is skipped, so the output is bit-identical to the base
  (`tests/test_gating.py`).

## Baselines
- `scratch`: a fresh model on the new task only.
- `finetune` / `replay`: whole model, new task row added to the embeddings. Sequential
  over the new tasks.
  - Replay uses **stored demos** of the old tasks, **50%** of each batch.
  - The proposal's ref [11] uses generated replay; that is not implemented.
- Modifier baselines: only `ours` vs `no_zk`. The base model has no input for s+.
- SDP: not implemented (proposal: "if time permits").

## Evaluation
- 50 rollouts per task, 3 training seeds. Evaluation seeds are disjoint from data seeds.
- Coverage: the share of demo modes that appear among successful rollouts.
- Consistency: 10 fixed latents × 10 runs each. For each latent, the share of the majority
  mode; then the mean over latents.
- Keep-out metrics:
  - success, success without entering the zone, entry rate
  - entry rate of the base on the same seed and z
  - clearance, and mean distance from the base path
