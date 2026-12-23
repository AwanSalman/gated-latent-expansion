#!/usr/bin/env bash
# GAN loss kept (lam_adv 0.1); R1 penalty on D at several strengths, KL 0.01 and 0.03.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
i=0; names=()
for kl in 0.01 0.03; do for g in 0.1 1 10; do
  n=r1_${g}_kl$kl; names+=($n)
  ( CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scripts/run_experiments.py --config configs/metaworld.yaml --seeds 0 \
      --stages base eval --set run_dir=runs/sweep_base/$n train_base.lam_kl=$kl train_base.r1_gamma=$g \
      > logs/sweep_$n.log 2>&1 \
    && $PY base_modes.py runs/sweep_base/$n/seed0/base/model.pt logs/modes_$n.json > logs/modes_$n.log 2>&1 ) &
  i=$((i + 1))
done; done
wait
for n in "${names[@]}"; do
  echo "$n | MT10-50 $(python3 -c "import json;print(round(json.load(open('runs/sweep_base/$n/seed0/base/results.json'))['old_success_mean'],3))" 2>/dev/null) | $(grep MEAN logs/modes_$n.log) | $(grep 'step=20000 ' logs/sweep_$n.log | grep -oE 'kl=[^ ]+|d=[^ ]+|r1=[^ ]+' | tr '\n' ' ')"
done
echo "R1 SWEEP DONE"
