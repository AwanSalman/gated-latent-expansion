#!/usr/bin/env bash
# Phase A: collect all Meta-World demos. Phase B: train + evaluate the MT10 base, seeds 0-2.
# Resources: both GPUs until CUTOFF (below), then GPU 0 only; total concurrency <= 32 cores.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
CUTOFF=$(date -d "2026-12-19 02:00 UTC" +%s)
mkdir -p logs

gpu_for() {  # $1 = job index
  if [ "$(date +%s)" -ge "$CUTOFF" ]; then echo 0; else echo $(( $1 % 2 )); fi
}

echo "[phase A] collect start $(date -u)"
$PY scripts/collect_data.py --config configs/metaworld.yaml > logs/collect.log 2>&1 \
  || { echo "[phase A] FAILED, see logs/collect.log"; exit 1; }
echo "[phase A] collect done $(date -u)"

echo "[phase B] base start $(date -u)"
for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$(gpu_for $s) $PY scripts/run_experiments.py --config configs/metaworld.yaml \
    --seeds $s --stages base eval > logs/base_seed$s.log 2>&1 &
done
wait
echo "[phase B] base done $(date -u)"
for s in 0 1 2; do
  f=runs/metaworld/seed$s/base/results.json
  if [ -f "$f" ]; then
    $PY -c "import json,sys; r=json.load(open('$f')); print('seed $s base mean', round(r['old_success_mean'],3), {k: v['success'] for k, v in r['old_tasks'].items()})"
  else
    echo "seed $s: no results.json (see logs/base_seed$s.log)"
  fi
done
echo "[phase B] ALL DONE"
