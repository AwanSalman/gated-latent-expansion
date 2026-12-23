#!/usr/bin/env bash
# Keep the adversarial loss (0.1), try milder KL weights; then check latent use.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
i=0
for k in 0.02 0.03 0.05; do
  n=kl$k
  ( CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scripts/run_experiments.py --config configs/metaworld.yaml --seeds 0 \
      --stages base eval --set run_dir=runs/sweep_base/$n train_base.lam_kl=$k > logs/sweep_$n.log 2>&1 \
    && $PY base_modes.py runs/sweep_base/$n/seed0/base/model.pt logs/modes_$n.json > logs/modes_$n.log 2>&1 ) &
  i=$((i + 1))
done
wait
for k in 0.02 0.03 0.05; do echo "kl$k $(grep MEAN logs/modes_kl$k.log)"; done
echo "KL SWEEP DONE"
