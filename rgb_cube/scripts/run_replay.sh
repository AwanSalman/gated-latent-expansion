#!/bin/bash
# RGB replay baseline: fine-tuning + replay of the stored base demonstrations (1:1 with the new skill's
# reconstruction). Starts when the base render finishes; one skill per GPU; then skill evaluations and
# the base-task forgetting test through the shared generator (14 workers per GPU).
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venv/bin/python
R=runs/baselines
B=models/base.pt
until grep -q "ALL DONE" logs/gen_base.log; do sleep 60; done
n=$(find data/base/data/base/train -name "*.h5" | wc -l); echo "[replay] base files: $n $(date -u)"
grep -E "episodes|wall" logs/gen_base.log | tail -3
[ "$n" -ge 1990 ] || { echo "[replay] base render incomplete, stopping"; exit 1; }
train() {  # gpu task
  if CUDA_VISIBLE_DEVICES=$1 $PY -m rgb_baselines.train --method replay --replay-data data/base/data --task $2 \
       --data data/$2 --out $R/replay_$2 --base $B --device cuda --batch 8 > logs/train_replay_$2.log 2>&1
  then echo "[train] replay_$2 done $(date -u)"; else echo "[train] replay_$2 FAILED $(date -u)"; fi
}
ev() {  # gpu name task extra...
  local gpu=$1 name=$2 task=$3; shift 3
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 --out $R/eval/$name "$@" \
       > logs/eval_$name.log 2>&1; then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
spec() { echo "$2" > $R/specs/$1.json; echo $R/specs/$1.json; }
train 0 waypoint &
train 1 keepout &
wait
for pair in "0 waypoint" "1 keepout"; do
  set -- $pair
  (
  ev $1 replay_$2 $2 --base $B --checkpoint $R/replay_$2/inference.pt
  ev $1 replay_$2_base base --policy rgb_baselines.policy:build --checkpoint \
     $(spec replay_$2_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/replay_$2/inference.pt\", \"skill_base\": \"$B\"}")
  ) &
done
wait
$PY - <<'PY' > $R/SUMMARY.txt
import json, pathlib
for d in sorted(pathlib.Path("runs/baselines/eval").iterdir()):
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    print(f"{d.name:22s} " + (f"{s['task']:9s} {s['successes']:3d}/{s['trials']} ({100*s['success_rate']:.1f}%)" if s else "missing"))
PY
cat $R/SUMMARY.txt
echo "ALL DONE $(date -u)"
