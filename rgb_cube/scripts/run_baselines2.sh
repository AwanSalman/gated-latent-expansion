#!/bin/bash
# Second launcher for the baselines; replaces run_baselines.sh once GPU 1 is available.
# Waypoint trainings (ours/ft/tail) continue on GPU 0 from the first launcher; Keepout trainings restart
# on GPU 1; sequential fine-tuning goes to GPU 0 after ft_waypoint; evaluations run two at a time
# (one per GPU, 14 workers each, <= 28 cores).
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venv/bin/python
R=runs/baselines
B=models/base.pt
mkdir -p $R/specs $R/eval logs
train() {  # gpu method task name base
  if CUDA_VISIBLE_DEVICES=$1 $PY -m rgb_baselines.train --method $2 --task $3 --data data/$3 --out $R/$4 --base $5 \
       --device cuda --batch 8 > logs/train_$4.log 2>&1; then echo "[train] $4 done $(date -u)"
  else echo "[train] $4 FAILED $(date -u)"; fi
}
wait_run() {  # name: wait for a run started by the first launcher
  while [ ! -f $R/$1/DONE.json ]; do
    if ! pgrep -f -- "--out $R/$1 " >/dev/null; then sleep 20; [ -f $R/$1/DONE.json ] || { echo "[train] $1 FAILED (no DONE.json) $(date -u)"; return 1; }; fi
    sleep 30
  done
  echo "[train] $1 done $(date -u)"
}
ev() {  # gpu name task extra-args...
  local gpu=$1 name=$2 task=$3; shift 3
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 --out $R/eval/$name "$@" \
       > logs/eval_$name.log 2>&1; then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
spec() { echo "$2" > $R/specs/$1.json; echo $R/specs/$1.json; }

echo "[start2] $(date -u)"
train 1 ours     keepout ours_keepout $B &
train 1 finetune keepout ft_keepout   $B &
train 1 tail     keepout tail_keepout $B &
if wait_run ft_waypoint; then
  $PY -m rgb_baselines.export_base --skill $R/ft_waypoint/inference.pt --base $B --out $R/ft_waypoint/base_after.pt
  train 0 finetune keepout seq_keepout $R/ft_waypoint/base_after.pt &
fi
wait_run ours_waypoint; wait_run tail_waypoint
wait
echo "[train] all done $(date -u)"

# stream on GPU 0 and stream on GPU 1, in parallel
(
ev 0 ours_waypoint waypoint --base $B --checkpoint $R/ours_waypoint/inference.pt
ev 0 tail_waypoint waypoint --base $B --checkpoint $R/tail_waypoint/inference.pt
ev 0 ft_waypoint   waypoint --base $B --checkpoint $R/ft_waypoint/inference.pt
ev 0 ft_waypoint_base base --policy rgb_baselines.policy:build --checkpoint \
   $(spec ft_waypoint_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/ft_waypoint/inference.pt\", \"skill_base\": \"$B\"}")
ev 0 seq_waypoint_after waypoint --policy rgb_baselines.policy:build --checkpoint \
   $(spec seq_waypoint_after "{\"mode\": \"skill\", \"skill\": \"$R/ft_waypoint/inference.pt\", \"skill_base\": \"$B\", \"backbone_from\": \"$R/seq_keepout/inference.pt\", \"backbone_base\": \"$R/ft_waypoint/base_after.pt\"}")
) &
(
ev 1 ours_keepout  keepout --base $B --checkpoint $R/ours_keepout/inference.pt
ev 1 tail_keepout  keepout --base $B --checkpoint $R/tail_keepout/inference.pt
ev 1 ft_keepout    keepout --base $B --checkpoint $R/ft_keepout/inference.pt
ev 1 ft_keepout_base base --policy rgb_baselines.policy:build --checkpoint \
   $(spec ft_keepout_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/ft_keepout/inference.pt\", \"skill_base\": \"$B\"}")
ev 1 seq_keepout keepout --base $R/ft_waypoint/base_after.pt --checkpoint $R/seq_keepout/inference.pt
ev 1 seq_base_after base --policy rgb_baselines.policy:build --checkpoint \
   $(spec seq_base_after "{\"mode\": \"shared_generator\", \"skill\": \"$R/seq_keepout/inference.pt\", \"skill_base\": \"$R/ft_waypoint/base_after.pt\"}")
) &
wait
$PY - <<'PY' > $R/SUMMARY.txt
import json, pathlib
for d in sorted(pathlib.Path("runs/baselines/eval").iterdir()):
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    print(f"{d.name:22s} " + (f"{s['task']:9s} {s['successes']:3d}/{s['trials']} ({100*s['success_rate']:.1f}%)" if s else "missing"))
PY
cat $R/SUMMARY.txt
echo "ALL DONE $(date -u)"
