#!/bin/bash
# 2 extra seeds for ours / tail / finetune / replay on Waypoint and Keepout (16 trainings,
# 4 per GPU) + Domain Expansion checkpoints evaluated on our renderer (GPU 1, 8 workers, during training).
# CPU stays <= 32 cores (8 trainings x 3 threads + 8 eval workers); then all evaluations, two streams x 14 workers.
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/seeds
B=models/base.pt
mkdir -p $R/eval $R/specs logs
echo "[start] $(date -u)"

# --- Domain Expansion re-evaluation on our renderer (evaluation only) ---
(
for task in waypoint keepout; do for variant in full source-data-free; do for role in expanded-base expanded-skill; do
  out=runs/baselines/domain_expansion/$task/$variant/$role
  if CUDA_VISIBLE_DEVICES=1 $PY -m baselines.domain_expansion.evaluate_skill --config baselines/domain_expansion/cube_$task.json \
       --role $role --base $B --checkpoint models/domain_expansion/cube-$task-$variant.pt --out $out --workers 8 --device cuda \
       > logs/de_${task}_${variant}_$role.log 2>&1
  then echo "[de] $task $variant $role $(grep -ho '"successes": [0-9]*' $out/*.json 2>/dev/null | head -1) $(date -u)"
  else echo "[de] $task $variant $role FAILED $(date -u)"; fi
done; done; done
echo "[de] all done $(date -u)"
) &
DE=$!

# --- trainings: job = name method task seed ---
joblist() {
  for s in 1 2; do
    for m in replay ours tail finetune; do echo "${m}_keepout_s$s $m keepout $((43 + 1000*s))"; done
    for m in replay ours tail finetune; do echo "${m}_waypoint_s$s $m waypoint $((44 + 1000*s))"; done
  done
}
train_one() {  # gpu name method task seed
  local gpu=$1 name=$2 method=$3 task=$4 seed=$5
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.train --method $method --seed $seed --task $task --data data/$task \
       --out $R/$name --base $B --device cuda --batch 8 > logs/train_seed_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R B
joblist | awk 'NR % 2 == 1' | xargs -P 4 -L 1 bash -c 'train_one 0 "$@"' _ & Q0=$!
joblist | awk 'NR % 2 == 0' | xargs -P 4 -L 1 bash -c 'train_one 1 "$@"' _ & Q1=$!
wait $Q0 $Q1
while pgrep -f "rgb_baselines.train --method .* --out $R/" >/dev/null; do sleep 30; done
echo "[train] all done $(date -u)"
wait $DE

# --- evaluations ---
ev() {  # gpu name task extra...
  local gpu=$1 name=$2 task=$3; shift 3
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --task $task --device cuda --workers 14 --out $R/eval/$name "$@" \
       > logs/eval_seed_$name.log 2>&1; then echo "[eval] $name $(grep -o '"successes": [0-9]*' $R/eval/$name/summary.json) $(date -u)"
  else echo "[eval] $name FAILED $(date -u)"; fi
}
spec() { echo "$2" > $R/specs/$1.json; echo $R/specs/$1.json; }
stream() {  # gpu seed
  local gpu=$1 s=$2
  for t in waypoint keepout; do
    for m in ours tail finetune replay; do ev $gpu ${m}_${t}_s$s $t --base $B --checkpoint $R/${m}_${t}_s$s/inference.pt; done
    for m in finetune replay; do
      ev $gpu ${m}_${t}_s${s}_base base --policy rgb_baselines.policy:build --checkpoint \
        $(spec ${m}_${t}_s${s}_base "{\"mode\": \"shared_generator\", \"skill\": \"$R/${m}_${t}_s$s/inference.pt\", \"skill_base\": \"$B\"}")
    done
  done
}
stream 0 1 &
stream 1 2 &
wait

# --- 3-seed summary (seed 0 = the runs in runs/baselines/eval) ---
$PY - <<'PY' | tee $R/SEEDS_SUMMARY.txt
import json, math, pathlib
def get(path):
    p = pathlib.Path(path) / "summary.json"
    return json.loads(p.read_text())["successes"] if p.exists() else None
first = {"ours": "ours", "tail": "tail", "finetune": "ft", "replay": "replay"}
print(f"{'method':9s} {'task':9s} {'test':12s} seed0 seed1 seed2   mean/256 (sd)")
for t in ("waypoint", "keepout"):
    for m in ("ours", "tail", "finetune", "replay"):
        for test, suffix in (("skill", ""), ("base after", "_base")):
            if test == "base after" and m in ("ours", "tail"):
                continue
            vals = [get(f"runs/baselines/eval/{first[m]}_{t}{suffix}")] + \
                   [get(f"runs/baselines/seeds/eval/{m}_{t}_s{s}{suffix}") for s in (1, 2)]
            ok = [v for v in vals if v is not None]
            mean = sum(ok) / len(ok) if ok else float("nan")
            sd = math.sqrt(sum((v - mean) ** 2 for v in ok) / (len(ok) - 1)) if len(ok) > 1 else float("nan")
            print(f"{m:9s} {t:9s} {test:12s} " + " ".join(f"{str(v):>5s}" for v in vals) + f"   {mean:6.1f} ({sd:.1f})")
PY
grep -h "^\[de\]" logs/run_seeds.log 2>/dev/null
echo "ALL DONE $(date -u)"
