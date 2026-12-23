#!/bin/bash
# Waypoint diversity check (64 test scenes x 8 codes): ours, fine-tuning, Hakan's released adapter.
# GPU 1 (EVAL_GPU), 14 workers; starts when 14 cores are free within the
# gate.sh limit.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
echo "[start] $(date -u)"
sleep $((RANDOM % 30))
wait_for 14 12
echo "[run] $(used) cores in use, limit $(limit) $(date -u)"
if CUDA_VISIBLE_DEVICES=$EVAL_GPU .venv/bin/python -m rgb_baselines.diversity --task waypoint \
     --model ours=runs/baselines/ours_waypoint/inference.pt --model finetune=runs/baselines/ft_waypoint/inference.pt \
     --model released=models/waypoint.pt --scenes 64 --codes 8 --workers 14 \
     --out runs/baselines/diversity/waypoint.json > logs/diversity_waypoint.log 2>&1
then echo "[done] $(date -u)"; tail -c 1200 logs/diversity_waypoint.log; else echo "[FAILED] $(date -u)"; fi
echo "ALL DONE $(date -u)"
