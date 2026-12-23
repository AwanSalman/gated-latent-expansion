#!/bin/bash
# Keepout LoRA-rank sweep for ours (released rank 8): ranks 32 and 64 on the same three seeds as the
# rank-8 runs (43 = seed 0, 1043, 2043). 6 trainings, 3 per GPU, 3 threads each (18 cores). Test and
# development evaluations are done by rgb_baselines/select_ckpt.py.
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/rank
mkdir -p $R logs
echo "[start] $(date -u)"
train_one() {  # gpu rank seedindex
  local gpu=$1 rank=$2 s=$3 seed=$((43 + 1000*$3)) name=ours_r$2_s$3
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.train --method ours --adapter-rank $rank --seed $seed --task keepout \
       --data data/keepout --out $R/$name --base models/base.pt --device cuda --batch 8 > logs/train_rank_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R
printf "0 32 0\n0 64 1\n0 32 2\n1 64 0\n1 32 1\n1 64 2\n" | xargs -P 6 -L 1 bash -c 'train_one "$@"' _
echo "ALL DONE $(date -u)"
