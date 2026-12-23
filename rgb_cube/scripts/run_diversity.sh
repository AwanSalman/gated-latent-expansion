#!/bin/bash
# Keepout diversity check, started after the baseline evaluations finish (one process per GPU, 14 workers each).
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=.venv/bin/python
R=runs/baselines
until grep -q "ALL DONE" logs/run_baselines2.log; do sleep 60; done
echo "[diversity] start $(date -u)"
mkdir -p $R/diversity
CUDA_VISIBLE_DEVICES=0 $PY -m rgb_baselines.diversity --model ours=$R/ours_keepout/inference.pt \
  --model released=models/keepout.pt --scenes 64 --codes 8 --workers 14 --out $R/diversity/gpu0.json > logs/diversity_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m rgb_baselines.diversity --model finetune=$R/ft_keepout/inference.pt \
  --model tail=$R/tail_keepout/inference.pt --scenes 64 --codes 8 --workers 14 --out $R/diversity/gpu1.json > logs/diversity_gpu1.log 2>&1 &
wait
for f in $R/diversity/gpu0.json $R/diversity/gpu1.json; do
  [ -f $f ] && $PY -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['summary'], indent=1))" $f || echo "MISSING $f"
done
echo "[diversity] ALL DONE $(date -u)"
