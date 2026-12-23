#!/bin/bash
# Sequential replay, Waypoint -> Keepout. Stage 1 = replay_waypoint (run_replay.sh). Stage 2 learns Keepout from
# its fine-tuned generator while rehearsing the base demos and the Waypoint demos (Waypoint through its own frozen
# add-ons + the shared generator). Then: Keepout, Waypoint-after and base-after evaluations.
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venv/bin/python
R=runs/baselines
B=models/base.pt
# Start as soon as stage 1 (replay_waypoint) is trained; the replay Keepout run may still be going.
until [ -f $R/replay_waypoint/DONE.json ]; do
  grep -qE "replay_waypoint FAILED|stopping" logs/run_replay.log && { echo "[seqreplay] stage 1 failed, stopping"; exit 1; }
  sleep 60
done
sleep 30  # let the trainer finish writing its final checkpoint
[ -f $R/replay_waypoint/DONE.json ] || { echo "[seqreplay] no replay_waypoint, stopping"; exit 1; }
echo "[seqreplay] start $(date -u)"
$PY -m rgb_baselines.export_base --skill $R/replay_waypoint/inference.pt --base $B --out $R/replay_waypoint/base_after.pt
if CUDA_VISIBLE_DEVICES=0 $PY -m rgb_baselines.train --method replay --replay-data data/base/data \
     --replay-skill $R/replay_waypoint/inference.pt --replay-skill-task waypoint --replay-skill-data data/waypoint/teacher \
     --replay-skill-base $B --task keepout --data data/keepout --out $R/seqreplay_keepout \
     --base $R/replay_waypoint/base_after.pt --device cuda --batch 8 > logs/train_seqreplay_keepout.log 2>&1
then echo "[train] seqreplay_keepout done $(date -u)"; else echo "[train] seqreplay_keepout FAILED $(date -u)"; exit 1; fi
ev() {  # gpu name task extra...
  local gpu=$1 name=$2 task=$3; shift 3
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 --out $R/eval/$name "$@" \
       > logs/eval_$name.log 2>&1; then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
spec() { echo "$2" > $R/specs/$1.json; echo $R/specs/$1.json; }
A=$R/replay_waypoint/base_after.pt
(
ev 0 seqreplay_keepout keepout --base $A --checkpoint $R/seqreplay_keepout/inference.pt
ev 0 seqreplay_base_after base --policy rgb_baselines.policy:build --checkpoint \
   $(spec seqreplay_base_after "{\"mode\": \"shared_generator\", \"skill\": \"$R/seqreplay_keepout/inference.pt\", \"skill_base\": \"$A\"}")
) &
ev 1 seqreplay_waypoint_after waypoint --policy rgb_baselines.policy:build --checkpoint \
   $(spec seqreplay_waypoint_after "{\"mode\": \"skill\", \"skill\": \"$R/replay_waypoint/inference.pt\", \"skill_base\": \"$B\", \"backbone_from\": \"$R/seqreplay_keepout/inference.pt\", \"backbone_base\": \"$A\"}") &
wait
$PY - <<'PY' > $R/SUMMARY.txt
import json, pathlib
for d in sorted(pathlib.Path("runs/baselines/eval").iterdir()):
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    print(f"{d.name:26s} " + (f"{s['task']:9s} {s['successes']:3d}/{s['trials']} ({100*s['success_rate']:.1f}%)" if s else "missing"))
PY
cat $R/SUMMARY.txt
echo "ALL DONE $(date -u)"
