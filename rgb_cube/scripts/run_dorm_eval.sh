#!/bin/bash
# Re-run the DoRM test evaluations (the first attempt ran out of GPU 0 memory): GPU 1, two streams of 14
# workers, each evaluation gated on cores and >= 12 GB free GPU memory. Then the DoRM summary.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/dorm
echo "[start] $(date -u)"
ev() {  # name task
  local name=$1 task=$2 try
  for try in 1 2 3; do
    [ -f $R/eval/$name/summary.json ] && return
    sleep $((RANDOM % 20)); wait_for 14 12
    rm -rf $R/eval/$name
    if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 \
         --out $R/eval/$name --base models/base.pt --checkpoint $R/$name/inference.pt > logs/eval_dorm_$name.log 2>&1
    then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"; return
    else echo "[eval] $name attempt $try FAILED $(date -u)"; fi
  done
}
( for n in dorm_a1 dormctx_a1 dorm_a01 dormctx_a01; do ev ${n}_keepout keepout; done ) &
sleep 90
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
