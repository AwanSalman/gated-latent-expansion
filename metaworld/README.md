# Gated Latent Expansion for Trajectory GANs

This is the code for the CS585 project. Each new skill is a switchable add-on with its own
latent z_k, on top of a frozen multimodal trajectory GAN. Open implementation choices are
listed in [DECISIONS.md](DECISIONS.md); all of them are config keys.

## Setup
Needs **Python 3.10–3.13** (Meta-World 3.1.1 does not install on 3.9 or older, or on 3.14).
```bash
python3 --version                      # check first; if too old, see below
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # CPU/MPS is fine for the toy; use a GPU server for Meta-World
python tests/test_gating.py            # checks "add-on off == base, bit for bit"
```
No suitable Python? On macOS: `brew install python@3.12`. With conda:
`conda create -n gle python=3.12 && conda activate gle`, then `pip install -r requirements.txt`.

## Layout
```
configs/        defaults.yaml + toy.yaml + metaworld.yaml (domain files override defaults)
gle/envs/       toy.py (2D point robot), metaworld_env.py, common.py (via-points, zones, modes)
gle/data/       collect.py (scripted demos), dataset.py (chunking, normalization, batches)
gle/models.py   Generator (+ gated LoRA add-ons), Encoder, Discriminator
gle/train.py    base training, add-on training, baselines (finetune / replay / scratch / no_zk)
gle/evaluate.py closed-loop rollouts and all metrics
scripts/        collect_data.py, train.py, eval.py, run_experiments.py, summarize.py
```

## Quick start (toy)
```bash
python scripts/collect_data.py --config configs/toy.yaml
python scripts/train.py base  --config configs/toy.yaml --out runs/toy/seed0/base
python scripts/train.py skill --config configs/toy.yaml --base runs/toy/seed0/base/model.pt \
       --name circle --method ours --out runs/toy/seed0/ours/circle
python scripts/train.py skill --config configs/toy.yaml --base runs/toy/seed0/base/model.pt \
       --name keepout --modifier --method ours --out runs/toy/seed0/ours/keepout
python scripts/eval.py runs/toy/seed0/ours/circle/model.pt
```

## Full protocol
The paper's results use the settings below (R1 penalty and KL weights; see
[runs/metaworld_final/README.md](runs/metaworld_final/README.md)). Without them the base reaches only 26–32% MT10 success.
```bash
SET="train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10"
python scripts/collect_data.py   --config configs/metaworld.yaml
python scripts/run_experiments.py --config configs/metaworld.yaml --set $SET          # all seeds, all stages
python scripts/run_experiments.py --config configs/metaworld.yaml --seeds 1 --stages base new --set $SET
python scripts/summarize.py runs/metaworld                                   # table + summary.csv
```
`run_experiments.py` skips models and results that already exist, so you can run stages
separately or on different machines that share the folder.

## Changing settings
Any config key can be overridden from the command line:
```bash
python scripts/train.py base --config configs/toy.yaml --out runs/try1 \
    --set model.z_dim=4 train_base.lam_lat=1.0 model.head.type=raw device=cuda:0
```
The config used is saved next to each model (`config.yaml`), and with it in `model.pt`.

## Checkpoints
Every `model.pt` holds the config, normalization stats, task list and all networks.
- **Skill checkpoints** include the frozen base, so they are self-contained.
- **Old-task evaluation** of a skill checkpoint runs with the add-on switched off.
