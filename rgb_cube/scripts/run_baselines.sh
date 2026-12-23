#!/bin/bash
# RGB Cube baselines for the CS585 paper, all on our re-rendered corpus with the released budgets
# (Waypoint 3,000 / Keepout 4,500 updates, batch 8, published seeds). GPU 0 only,
# CPU under 32 cores (6 trainings x 4 threads, then evaluations with 16 workers one at a time).
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
PY=.venv/bin/python
R=runs/baselines
mkdir -p $R/specs $R/eval logs
train() {  # method task name base
  if $PY -m rgb_baselines.train --method $1 --task $2 --data data/$2 --out $R/$3 --base $4 \
       --device cuda --batch 8 > logs/train_$3.log 2>&1; then echo "[train] $3 done $(date -u)"
  else echo "[train] $3 FAILED $(date -u)"; fi
}
ev() {  # name task extra-args...
  local name=$1 task=$2; shift 2
  if $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 16 --out $R/eval/$name "$@" \
       > logs/eval_$name.log 2>&1; then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
spec() { echo "$2" > $R/specs/$1.json; echo $R/specs/$1.json; }

echo "[start] $(date -u)"
train finetune waypoint ft_waypoint models/base.pt & FT_W=$!
train ours     waypoint ours_waypoint models/base.pt &
train tail     waypoint tail_waypoint models/base.pt &
train ours     keepout  ours_keepout  models/base.pt &
train finetune keepout  ft_keepout    models/base.pt &
train tail     keepout  tail_keepout  models/base.pt &
wait $FT_W
$PY -m rgb_baselines.export_base --skill $R/ft_waypoint/inference.pt --base models/base.pt --out $R/ft_waypoint/base_after.pt
train finetune keepout seq_keepout $R/ft_waypoint/base_after.pt &
wait
echo "[train] all done $(date -u)"

B=models/base.pt
ev ours_waypoint waypoint --base $B --checkpoint $R/ours_waypoint/inference.pt
ev ours_keepout  keepout  --base $B --checkpoint $R/ours_keepout/inference.pt
ev tail_waypoint waypoint --base $B --checkpoint $R/tail_waypoint/inference.pt
ev tail_keepout  keepout  --base $B --checkpoint $R/tail_keepout/inference.pt
ev ft_waypoint   waypoint --base $B --checkpoint $R/ft_waypoint/inference.pt
ev ft_keepout    keepout  --base $B --checkpoint $R/ft_keepout/inference.pt
ev ft_waypoint_base base --policy rgb_baselines.policy:build --checkpoint \
   $(spec ft_waypoint_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/ft_waypoint/inference.pt\", \"skill_base\": \"$B\"}")
ev ft_keepout_base base --policy rgb_baselines.policy:build --checkpoint \
   $(spec ft_keepout_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/ft_keepout/inference.pt\", \"skill_base\": \"$B\"}")
ev seq_keepout keepout --base $R/ft_waypoint/base_after.pt --checkpoint $R/seq_keepout/inference.pt
ev seq_waypoint_after waypoint --policy rgb_baselines.policy:build --checkpoint \
   $(spec seq_waypoint_after "{\"mode\": \"skill\", \"skill\": \"$R/ft_waypoint/inference.pt\", \"skill_base\": \"$B\", \"backbone_from\": \"$R/seq_keepout/inference.pt\", \"backbone_base\": \"$R/ft_waypoint/base_after.pt\"}")
ev seq_base_after base --policy rgb_baselines.policy:build --checkpoint \
   $(spec seq_base_after "{\"mode\": \"shared_generator\", \"skill\": \"$R/seq_keepout/inference.pt\", \"skill_base\": \"$R/ft_waypoint/base_after.pt\"}")
$PY - <<'PY' > $R/SUMMARY.txt
import json, pathlib
for d in sorted(pathlib.Path("runs/baselines/eval").iterdir()):
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    print(f"{d.name:22s} " + (f"{s['task']:9s} {s['successes']:3d}/{s['trials']} ({100*s['success_rate']:.1f}%)" if s else "missing"))
PY
cat $R/SUMMARY.txt
echo "ALL DONE $(date -u)"
