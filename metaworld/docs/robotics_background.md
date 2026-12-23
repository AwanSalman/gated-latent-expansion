# Robotics Background for the Gated Latent Expansion Project

Nov 23, 2026 · Akmuhammet

## 1. The big picture: learning skills from demonstrations

Our project teaches a simulated robot arm new skills by copying examples, without breaking skills it already has. This is called **imitation learning**: instead of programming each motion or rewarding trial and error, we show the robot recorded demonstrations and train a network to reproduce them.

The simplest form, **behavior cloning**, is plain supervised learning: input = what the robot sees, label = what the demonstrator did. It is popular because it needs no reward function and no risky exploration on real hardware.

Two complications drive our design:

- **Demonstrations disagree.** One person passes an obstacle on the left, another on the right. Both are correct, but their average drives straight into the obstacle (Section 4).
- **Robots must keep learning.** When a model trained on 10 tasks is trained further on an 11th, it tends to forget the first 10 (Section 5).

The proposal answers both: a generative model (a GAN) that keeps the different ways of doing a task, plus switchable add-ons for new skills that never touch the original network.

## 2. Core vocabulary

A robot repeatedly reads its **state**, picks an **action**, and the world moves forward one **step**. Everything else builds on that loop.

| Term | Meaning | In our project |
| --- | --- | --- |
| State / observation *s* | Numbers describing the current situation | Gripper, object and goal positions (13 numbers in Meta-World, 6 in the toy) |
| Action *a* | The command sent to the robot for one step | Gripper move in x, y, z plus open/close (4 numbers); a 2D velocity in the toy |
| Policy | The function state → action; the thing we learn | The generator *G* |
| Episode / rollout / trajectory | One attempt from start to success or timeout | Up to 300 steps (Meta-World) or 150 (toy) |
| Demonstration (demo) | A recorded episode by an expert | Produced by Meta-World's scripted controllers |
| Task | A goal the robot must achieve | reach, push, open a door, ... |
| Success | A task-specific check at the end | e.g. puck within a few cm of the goal |
| End effector (EE) | The tip of the arm, here the gripper | Its path is what we look at for modes and keep-out |
| Seed | Fixes the random start (object positions etc.) | Train and test seeds never overlap |

**Open loop vs. closed loop.** Open loop means planning the whole motion once and playing it blind. Closed loop means looking again and correcting as you go. Robots almost always need closed loop, because small errors pile up.

**Distribution shift.** A cloned policy is trained only on states the expert visited. Once it makes a small mistake it lands in a state it never saw, and errors compound. This is the classic weakness of behavior cloning and the reason we test in closed loop, never just on held-out demos.

## 3. Action chunks and replanning

Our policy predicts **16 future actions at once** (an *action chunk*), runs the first 8, then looks again and predicts a new chunk. This is the middle ground between one action per step and one plan per episode.

```
                     z drawn once per attempt
                               |
                               v
 [Read the state s] --> [Predict 16 actions] --> [Execute the first 8]
         ^                                                 |
         +------- replan until success or time limit ------+
```

- **Why chunks:** predicting several steps together gives smooth, consistent motions. Picking each step separately lets the policy flip between strategies mid-motion, for example left on one step and right on the next.
- **Why replan:** executing only half the chunk keeps the loop closed, so the robot can correct drift.
- **Smooth curve:** the generator outputs 6 control points of a B-spline per action dimension, and these are expanded to 16 steps. The motion is smooth by construction.
- **z once per attempt:** the random input z decides *how* the task is done (left or right). It is drawn at the start and kept for every replan, so the robot does not change its mind halfway.

The same chunk-and-replan pattern is used by recent policies such as ACT and Diffusion Policy.

## 4. Multimodal demonstrations and generative policies

When demos show several valid ways to do a task, a policy trained with squared error learns their **average**, and the average can be invalid. If half the demos pass an obstacle on the left and half on the right, the mean path goes straight through it. Each distinct way of doing the task is called a **mode**.

The fix is to learn the whole **distribution** of good actions, then sample one. Generative models do this:

| Model family | How it samples a behavior | Used in |
| --- | --- | --- |
| VAE (variational autoencoder) | Encode a demo to a latent z, decode z to actions | ACT |
| GAN (generative adversarial network) | Random z → generator; a discriminator judges real vs. generated | Our base model |
| Diffusion | Start from noise, denoise step by step into actions | Diffusion Policy, SDP |

**BicycleGAN** (our base) combines the VAE and GAN ideas so that z really controls the mode:

1. **Reconstruction:** an encoder reads a demo and outputs its z; the generator must reproduce the demo from that z. This ties z to concrete behavior.
2. **Adversarial:** a discriminator pushes generated chunks to look like real ones, keeping them sharp rather than averaged.
3. **Latent recovery:** from a random z the generator makes actions, and the encoder must recover z from them. This stops the generator from ignoring z.
4. **KL term:** keeps the encoder's z values close to a standard normal, so random z at test time looks like the z seen in training.

The StyleGAN-like part means z first passes through a small *mapping network* to a **style** w. Then w adjusts a scale and shift in every layer, which gives the latent a strong, consistent influence on the output.

**Mode labels in our data.** The scripted experts in our datasets are deterministic, so we create modes on purpose. Each demo first goes to a **via-point** offset left or right of the expert's normal path, then the expert finishes the task. We label each demo by which side its path bulges to. The same check labels the robot's own rollouts at test time, which lets us measure whether a model reproduces both modes.

## 5. Continual learning, forgetting and adapters

**Continual learning** means training on tasks one after another rather than all at once. When you fine-tune a network on a new task, the weight updates that help the new task usually hurt the old ones. This is **catastrophic forgetting**.

The usual remedies, each one a baseline or an idea in our project:

| Approach | Idea | Trade-off |
| --- | --- | --- |
| Fine-tuning | Keep training all weights on the new task | Simple; forgets old tasks (our lower bound) |
| Replay | Mix stored (or generated) old data into every batch | Forgets less; needs old data and more compute |
| Regularization (e.g. EWC) | Penalize changes to weights important for old tasks | Partial protection, extra loss term |
| Parameter isolation / adapters | Freeze the original network, add new small parts per task | Zero forgetting; parameters grow with each task |

**Adapters and LoRA.** An adapter is a small module added to a frozen network. LoRA (low-rank adaptation) is the most common kind. It adds a correction B·A to a weight matrix W, where A and B are thin matrices (rank 8 here), so the layer computes with W + B·A. With B started at zero, the add-on changes nothing until it is trained.

**What our method adds.** Each new skill k gets LoRA corrections, extra per-layer modulation, and its own random input z_k. A **gate** g_k ∈ {0, 1} switches all of it on or off:

- **Gate off:** the network is bit-for-bit the original, so old skills are provably not forgotten (`tests/test_gating.py` checks this).
- **Gate on:** the new skill runs, and z_k picks *which way* it is done. Earlier adapters such as TAIL learn just one behavior per task.

Two kinds of skills are tested:

- **New task:** something the base never did (e.g. hammer).
- **Modifier:** changes how an old task is done. Ours adds a **keep-out zone** (a forbidden sphere) on the path. The robot must detour around it, and z_k picks the side. An extra loss, L_keep, keeps the motion close to the original everywhere else.

## 6. Simulators and benchmarks we use

All experiments run in simulation: it is free, safe, exactly repeatable from a seed, and the success check is built in.

**Meta-World** (v3, Farama Foundation) is a set of 50 manipulation tasks for a simulated 7-joint Sawyer arm, built on the MuJoCo physics engine.

- **Control:** we do not command the joints directly; the action moves the gripper by a small (x, y, z) offset and sets the gripper force. This makes the problem much easier than real joint control.
- **Scripted experts:** each task ships with a hand-written controller ("go above the puck, drop down, push to the goal") that succeeds almost every time. We use these as demonstrators, so no human data is needed.
- **Randomness:** each reset places objects and goals at random within a small region; the seed fixes it.
- **Observation:** 39 numbers per step. We keep 13: gripper position and opening, object positions, goal position.

| Set | Tasks | Role here |
| --- | --- | --- |
| MT10 | reach, push, pick-place, door-open, drawer-open, drawer-close, button-press-topdown, peg-insert-side, window-open, window-close | Base tasks, 200 demos each |
| From Continual World | hammer, push-wall, faucet-close, push-back | New tasks, 10–100 demos each |
| Keep-out modifier | reach, door-open, button-press-topdown, drawer-close | Same tasks with a forbidden sphere on the path |

**Continual World** is a continual-learning benchmark built from Meta-World task sequences. We borrow four of its tasks that are not in MT10.

**2D toy (ours).** A point robot on a 2×2 square, with actions as 2D velocities. Base tasks: reach a goal, push a disc to a goal. New task: circle a target once, clockwise or counter-clockwise. Modifier: a keep-out disc. It trains in minutes, and every path can be plotted and inspected by eye, so we debug here before Meta-World.

## 7. How robot policies are evaluated

The main number is **success rate**: run the policy in closed loop from many random starts and count the episodes that pass the task's success check. Training loss is only a sanity check; a low loss does not mean the robot succeeds.

Our protocol (Sec. V of the proposal): 50 rollouts per task, 3 training seeds, start positions never seen in the demos.

| Question | Metric |
| --- | --- |
| Are old skills kept? | Old-task success after each new skill is added |
| Is the new skill learned? | New-task success, also as demo count goes 10 → 100 |
| Are its variations kept? | **Coverage:** share of demo modes that appear in successful rollouts |
| Can we choose the variation? | **Consistency:** fix z_k, run 10 times, share of runs in the same mode |
| Does the modifier work? | Success without entering the zone; entry rate vs. the base on the same start |
| Is the edit local? | Mean distance between the modified and the original gripper path |

**Pitfalls to watch for:**

- **Mode collapse:** a GAN produces only one mode. Coverage stays at 50% even though success looks fine.
- **Ignored latent:** the generator gives the same output for any z. The latent-recovery loss stays near 1 and consistency is meaningless. Our first toy runs showed this.
- **GAN instability:** the discriminator wins, the generator gets no useful gradient, and success drops over training. This happened with adversarial weight 1.0, so the default is now 0.1. The proposal's fallback is weight 0.
- **Too few rollouts:** with 50 runs, a success rate is only accurate to about ±7 percentage points. Use the 3 seeds before claiming a difference.
- **Leaking start positions:** test seeds must differ from demo seeds, or the score measures memorization.

## 8. Where each idea lives in our code

| Concept | Symbol in the proposal | Code |
| --- | --- | --- |
| Environment, state, success check | s | `gle/envs/toy.py`, `gle/envs/metaworld_env.py` |
| Scripted expert + via-point modes | — | `gle/envs/common.py` (`ViaExpert`, `make_via`) |
| Keep-out zone placement | s⁺ | `gle/envs/common.py` (`place_zone`) |
| Mode label of a path | — | `classify_mode` in each env |
| Demo collection | — | `gle/data/collect.py`, `scripts/collect_data.py` |
| Action chunks, normalization | a | `gle/data/dataset.py` |
| Generator, mapping network, style | G, f, w | `gle/models.py` (`Generator`) |
| Encoder, discriminator | E, D | `gle/models.py` |
| Skill add-on, LoRA, gate | z_k, M_k, A_k, ΔW, g_k | `Skill`, `LoRALinear` in `gle/models.py` |
| Losses (L_adv, L_rec, L_lat, KL, L_keep) | Eq. 1–3 | `gle/train.py` (`gan_step`, `train_skill`) |
| Baselines | — | `gle/train.py` (`_train_joint`) |
| Rollouts and metrics | — | `gle/evaluate.py` |
| All tunable settings | λ's, sizes | `configs/*.yaml`, explained in `DECISIONS.md` |

## 9. Further reading

In suggested order. Titles are from the proposal's references and general knowledge; look them up by title on arXiv or Google Scholar.

1. Zhu et al., *Toward Multimodal Image-to-Image Translation* (BicycleGAN), NeurIPS 2017. Read it first: the base model's losses come from here.
2. Chi et al., *Diffusion Policy*, RSS 2023. Its introduction is the clearest explanation of multimodal demos and action chunks with replanning.
3. Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023. Action chunking with a VAE latent.
4. Hu et al., *LoRA*, ICLR 2022. Only Sections 1–4 are needed.
5. Liu et al., *TAIL: Task-specific Adapters for Imitation Learning*, ICLR 2024. The closest prior work; our `no_zk` baseline mimics it.
6. Kirkpatrick et al., *Overcoming Catastrophic Forgetting in Neural Networks* (EWC), PNAS 2017. The classic forgetting paper.
7. Yu et al., *Meta-World*, CoRL 2019, and the [Metaworld code](https://github.com/Farama-Foundation/Metaworld). Task list and success definitions.
8. Wołczyk et al., *Continual World*, NeurIPS 2021. Where our four new tasks come from.
9. Wang et al., *Sparse Diffusion Policy*, CoRL 2024. The optional comparison.

For a gentle general introduction to behavior cloning and distribution shift, Ross et al., *A Reduction of Imitation Learning to No-Regret Online Learning* (DAgger), AISTATS 2011, Section 1 is enough.
