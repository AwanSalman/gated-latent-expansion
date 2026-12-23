#!/bin/bash
# Diversity-sensitive (mode-seeking) loss + free bits for ours on Keepout (seed 43 = seed 0).
# weights 3 / 10 / 30 at rank 8, and 10 at rank 64; tau 0.1, free bits 0.5 nats per dimension.
# Starts after run_dorm_eval.sh has finished, on GPU 1 (EVAL_GPU), 4 trainings x 3 threads (12 cores), when
# 12 cores are free within the gate.sh limit and >= 16 GB GPU memory are free. Then: test evaluation + Keepout diversity check (64 scenes x 8 codes), 14 workers.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/div
mkdir -p $R/eval logs
echo "[start] $(date -u)"
touch logs/div_waiting
while pgrep -f "bash run_dorm_eval.sh" >/dev/null; do sleep 60; done
wait_for 12 16
echo "[train] starting with $(used) cores in use, limit $(limit) $(date -u)"
train_one() {  # name weight rank
  local name=$1 w=$2 rank=$3
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.train --method ours --adapter-rank $rank --diversity-weight $w \
       --diversity-tau 0.1 --free-bits 0.5 --task keepout --data data/keepout --out $R/$name --base models/base.pt \
       --device cuda --batch 8 > logs/train_div_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R EVAL_GPU
printf "div3_r8 3 8\ndiv10_r8 10 8\ndiv30_r8 30 8\ndiv10_r64 10 64\n" | xargs -P 4 -L 1 bash -c 'train_one "$@"' _
rm -f logs/div_waiting
echo "[train] all done $(date -u)"
for n in div3_r8 div10_r8 div30_r8 div10_r64; do
  wait_for 14 12
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task keepout --device cuda --workers 14 --base models/base.pt \
       --checkpoint $R/$n/inference.pt --out $R/eval/$n > logs/eval_div_$n.log 2>&1
  then echo "[eval] $n $(grep -o '"successes": [0-9]*' $R/eval/$n/summary.json) $(date -u)"; else echo "[eval] $n FAILED $(date -u)"; fi
  wait_for 14 12
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU OMP_NUM_THREADS=1 $PY -m rgb_baselines.diversity --model $n=$R/$n/inference.pt --scenes 64 --codes 8 \
       --workers 14 --out $R/diversity_$n.json > logs/diversity_$n.log 2>&1
  then echo "[diversity] $n $(tail -c 400 logs/diversity_$n.log | tr '\n' ' ')"; else echo "[diversity] $n FAILED $(date -u)"; fi
done
echo "ALL DONE $(date -u)"
