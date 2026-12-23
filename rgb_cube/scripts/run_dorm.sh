#!/bin/bash
# DoRM baseline (frozen base + new mapping/affine M&A module, style = a*new + (1-a)*base).
# Variants: pure a=1, pure a=0.1, +context a=1, +context a=0.1; Waypoint (seed 44) and Keepout (seed 43);
# same recipe, budget and batch as every other method. 8 trainings, 4 per GPU, 2 threads each (16 cores)
# next to the seed run's evaluations (28 workers): <= 48 cores. Evaluations (after the seed run is done):
# GPU 0 only, two streams x 14 workers (<= 32 cores, 1 GPU).
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/dorm
B=models/base.pt
mkdir -p $R/eval logs
echo "[start] $(date -u)"

joblist() {  # name task alpha context
  for t in keepout waypoint; do
    echo "dorm_a1_$t $t 1.0 0"; echo "dorm_a01_$t $t 0.1 0"
    echo "dormctx_a1_$t $t 1.0 1"; echo "dormctx_a01_$t $t 0.1 1"
  done
}
train_one() {  # gpu name task alpha context
  local gpu=$1 name=$2 task=$3 alpha=$4 ctx=$5 extra=""
  [ "$ctx" = 1 ] && extra="--dorm-context"
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.train --method dorm --dorm-alpha $alpha $extra --task $task \
       --data data/$task --out $R/$name --base $B --device cuda --batch 8 > logs/train_dorm_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R B
joblist | awk 'NR % 2 == 1' | xargs -P 4 -L 1 bash -c 'train_one 0 "$@"' _ & Q0=$!
joblist | awk 'NR % 2 == 0' | xargs -P 4 -L 1 bash -c 'train_one 1 "$@"' _ & Q1=$!
wait $Q0 $Q1
echo "[train] all done $(date -u)"
while pgrep -f "bash run_seeds.sh" >/dev/null; do sleep 60; done   # do not stack on the seed run's evaluations

ev() {  # name task
  local name=$1 task=$2
  if CUDA_VISIBLE_DEVICES=0 $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 \
       --out $R/eval/$name --base $B --checkpoint $R/$name/inference.pt > logs/eval_dorm_$name.log 2>&1
  then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
( for n in dorm_a1 dormctx_a1 dorm_a01 dormctx_a01; do ev ${n}_keepout keepout; done ) &
( for n in dorm_a1 dormctx_a1 dorm_a01 dormctx_a01; do ev ${n}_waypoint waypoint; done ) &
wait
$PY - <<'PY' > $R/DORM_SUMMARY.txt
import json, pathlib
def get(p):
    f = pathlib.Path(p) / "summary.json"
    return json.loads(f.read_text())["successes"] if f.exists() else None
print("DoRM on RGB Cube, /256, released seeds (Waypoint 44, Keepout 43); ours/tail = seed-0 runs")
print(f"{'variant':14s} {'waypoint':>9s} {'keepout':>8s}")
for v in ("dorm_a1", "dorm_a01", "dormctx_a1", "dormctx_a01"):
    print(f"{v:14s} {str(get(f'runs/baselines/dorm/eval/{v}_waypoint')):>9s} {str(get(f'runs/baselines/dorm/eval/{v}_keepout')):>8s}")
for m in ("ours", "tail"):
    print(f"{m:14s} {str(get(f'runs/baselines/eval/{m}_waypoint')):>9s} {str(get(f'runs/baselines/eval/{m}_keepout')):>8s}")
PY
cat $R/DORM_SUMMARY.txt
echo "ALL DONE $(date -u)"
