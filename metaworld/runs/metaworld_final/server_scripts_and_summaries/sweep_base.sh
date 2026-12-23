#!/usr/bin/env bash
# Base-model fix sweep, seed 0. Each config: train 1 base + evaluate on MT10 (50 rollouts/task).
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
declare -A CFG=(
  [adv0]="train_base.lam_adv=0"
  [adv002]="train_base.lam_adv=0.02"
  [kl01]="train_base.lam_kl=0.1"
  [adv0_kl01]="train_base.lam_adv=0 train_base.lam_kl=0.1"
  [weakD]="train_base.lr_d=5.0e-5"
  [steps5k]="train_base.steps=5000"
)
i=0
for n in "${!CFG[@]}"; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scripts/run_experiments.py --config configs/metaworld.yaml --seeds 0 \
    --stages base eval --set run_dir=runs/sweep_base/$n ${CFG[$n]} > logs/sweep_$n.log 2>&1 &
  i=$((i + 1))
done
wait
for n in "${!CFG[@]}"; do
  f=runs/sweep_base/$n/seed0/base/results.json
  [ -f $f ] && $PY -c "import json; r=json.load(open('$f')); print('$n', round(r['old_success_mean'],3), {k: v['success'] for k,v in r['old_tasks'].items()})" || echo "$n FAILED"
done
echo "SWEEP DONE"
