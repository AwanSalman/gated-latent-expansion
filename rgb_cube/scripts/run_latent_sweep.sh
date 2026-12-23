#!/bin/bash
# Keepout latent-strength sweep for "ours" (posterior collapse fix attempt), 2 runs per GPU, then
# 256-case evaluation and the 64x8 diversity check for each variant.
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venv/bin/python
R=runs/baselines/latent_sweep
B=models/base.pt
mkdir -p $R/eval logs
train() {  # gpu name extra...
  local gpu=$1 name=$2; shift 2
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.train --method ours "$@" --task keepout --data data/keepout \
       --out $R/$name --base $B --device cuda --batch 8 > logs/train_ls_$name.log 2>&1; then echo "[train] $name done $(date -u)"
  else echo "[train] $name FAILED $(date -u)"; fi
}
echo "[start] $(date -u)"
train 0 lat4      --latent-scale 4 &
train 0 lat10     --latent-scale 10 &
train 1 lat10_ev1 --latent-scale 10 --cycle-every 1 --cycle-batch 8 &
train 1 lat4_keep0 --latent-scale 4 --keep 0 &
wait
for pair in "0 lat4 lat10" "1 lat10_ev1 lat4_keep0"; do
  set -- $pair; gpu=$1; shift
  (
  for n in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --task keepout --device cuda --workers 14 \
      --base $B --checkpoint $R/$n/inference.pt --out $R/eval/$n > logs/eval_ls_$n.log 2>&1 \
      && echo "[eval] $n $(grep -o '"successes": [0-9]*' $R/eval/$n/summary.json) $(date -u)" || echo "[eval] $n FAILED"
  done
  CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.diversity $(for n in "$@"; do echo --model $n=$R/$n/inference.pt; done) \
    --scenes 64 --codes 8 --workers 14 --out $R/diversity_gpu$gpu.json > logs/diversity_ls_gpu$gpu.log 2>&1 \
    && echo "[diversity] gpu$gpu done $(date -u)" || echo "[diversity] gpu$gpu FAILED"
  ) &
done
wait
for f in $R/diversity_gpu0.json $R/diversity_gpu1.json; do
  [ -f $f ] && $PY -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['summary'], indent=1))" $f || echo "MISSING $f"
done
echo "ALL DONE $(date -u)"
