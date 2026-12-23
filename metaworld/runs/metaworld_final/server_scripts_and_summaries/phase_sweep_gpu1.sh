#!/usr/bin/env bash
# GPU 1 helper for the demo sweep:
# trains + evaluates the scratch n=50 points (12 models), 8 at a time, so total CPU use stays <= 32 cores.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
SET="run_dir=runs/metaworld_r1_skl01 train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10"
echo "[gpu1] start $(date -u)"
for s in 0 1 2; do for t in hammer push-wall faucet-close push-back; do echo "$s $t"; done; done | \
  xargs -P 8 -L 1 bash -c 'CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_experiments.py --config configs/metaworld.yaml \
    --seeds $0 --stages sweep eval --sweep_methods scratch --set '"$SET"' "tasks.new=[$1]" "eval.demo_sweep=[50]" \
    > logs/sweep_gpu1_s$0_scratch_$1.log 2>&1'
echo "[gpu1] ALL DONE $(date -u)"
