#!/bin/bash
# Ablation of the failed diversity runs (Keepout success fell from ~145 to 8-44 /256).
# fb_only: free bits 0.5 without the diversity term; div3_nofb: diversity weight 3 (tau 0.1) without free bits.
# GPU 1 (EVAL_GPU), 2 trainings x 3 threads, core and memory limits via gate.sh.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/divabl
mkdir -p $R/eval logs
echo "[start] $(date -u)"
wait_for 6 12
echo "[train] starting with $(used) cores in use, limit $(limit) $(date -u)"
train_one() {  # name weight freebits
  local name=$1 w=$2 fb=$3
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.train --method ours --adapter-rank 8 --diversity-weight $w \
       --diversity-tau 0.1 --free-bits $fb --task keepout --data data/keepout --out $R/$name --base models/base.pt \
       --device cuda --batch 8 > logs/train_divabl_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R EVAL_GPU
printf "fb_only 0 0.5\ndiv3_nofb 3 0\n" | xargs -P 2 -L 1 bash -c 'train_one "$@"' _
echo "[train] all done $(date -u)"
for n in fb_only div3_nofb; do
  wait_for 14 12
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task keepout --device cuda --workers 14 --base models/base.pt \
       --checkpoint $R/$n/inference.pt --out $R/eval/$n > logs/eval_divabl_$n.log 2>&1
  then echo "[eval] $n $(grep -o '"successes": [0-9]*' $R/eval/$n/summary.json) $(date -u)"; else echo "[eval] $n FAILED $(date -u)"; fi
  wait_for 14 12
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU OMP_NUM_THREADS=1 $PY -m rgb_baselines.diversity --model $n=$R/$n/inference.pt --scenes 64 --codes 8 \
       --workers 14 --out $R/diversity_$n.json > logs/diversity_divabl_$n.log 2>&1
  then echo "[diversity] $n $(tail -c 300 logs/diversity_divabl_$n.log | tr '\n' ' ')"; else echo "[diversity] $n FAILED $(date -u)"; fi
done
echo "ALL DONE $(date -u)"
