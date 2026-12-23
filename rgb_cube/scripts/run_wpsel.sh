#!/bin/bash
# Waypoint checkpoint selection, same protocol as Keepout.
# Retrain the 15 Waypoint runs (ours / tail / finetune / replay / DoRM+ctx a=1, seeds 44/1044/2044) with
# checkpoints every 1000 steps. Training is deterministic, so step 3000 equals the existing final checkpoints
# (checked in wpsel.py). Then 128 development resets per step (64101101+, latent 71101), pick the best step
# (ties -> later), and test it on the 256 held-out resets (plus base-after for finetune/replay).
# Resources: both GPUs, at most 48 cores.
#   training: 3 per GPU x OMP 3 threads = 18 cores; evaluations: 4 streams x 12 workers = 48 cores.
set -u
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/wpsel
B=models/base.pt
mkdir -p $R/dev $R/eval $R/specs logs
echo "[start] $(date -u)"

joblist() {
  for s in 0 1 2; do
    seed=$((44 + 1000*s))
    for m in replay ours tail finetune; do echo "${m}_s$s $seed --method $m"; done
    echo "dormctx_s$s $seed --method dorm --dorm-alpha 1.0 --dorm-context"
  done
}
train_one() {  # gpu name seed method-args...
  local gpu=$1 name=$2 seed=$3; shift 3
  if [ -f $R/$name/DONE.json ]; then echo "[train] $name already done"; return; fi
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.train "$@" --seed $seed --save-every 1000 --task waypoint \
       --data data/waypoint --out $R/$name --base $B --device cuda --batch 8 > logs/train_wpsel_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R B
joblist | awk 'NR % 2 == 1' | xargs -P 3 -L 1 bash -c 'train_one 0 "$@"' _ & Q0=$!
joblist | awk 'NR % 2 == 0' | xargs -P 3 -L 1 bash -c 'train_one 1 "$@"' _ & Q1=$!
wait $Q0 $Q1
echo "[train] all done $(date -u)"

# --- development evaluations: 15 runs x 3 steps ---
OMP_NUM_THREADS=1
dev_one() {  # gpu name step
  local gpu=$1 name=$2 st=$3 out=$R/dev/$2_step$3
  [ -f $out/summary.json ] && return
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_baselines.develop --task waypoint --base $B \
       --checkpoint $R/$name/step_$(printf %06d $st).pt --workers 12 --out $out > logs/dev_wpsel_${name}_$st.log 2>&1
  then echo "[dev] $name $st $(grep -o '"successes": [0-9]*' $out/summary.json) $(date -u)"
  else echo "[dev] $name $st FAILED $(date -u)"; fi
}
export -f dev_one
devlist() { joblist | while read name rest; do for st in 1000 2000 3000; do echo "$name $st"; done; done; }
devlist | awk 'NR % 2 == 1' | xargs -P 2 -L 1 bash -c 'dev_one 0 "$@"' _ & Q0=$!
devlist | awk 'NR % 2 == 0' | xargs -P 2 -L 1 bash -c 'dev_one 1 "$@"' _ & Q1=$!
wait $Q0 $Q1
echo "[dev] all done $(date -u)"

# --- selection + test jobs (wpsel.py writes one command per line) ---
$PY rgb_baselines/wpsel.py jobs > $R/test_jobs.txt
echo "[test] $(wc -l < $R/test_jobs.txt) jobs"
test_one() {  # gpu out args...
  local gpu=$1 out=$2; shift 2
  [ -f $out/summary.json ] && return
  if CUDA_VISIBLE_DEVICES=$gpu $PY -m rgb_cube.benchmark evaluate --device cuda --workers 12 --out $out "$@" \
       > logs/test_wpsel_$(basename $out).log 2>&1
  then echo "[test] $(basename $out) $(grep -o '"successes": [0-9]*' $out/summary.json) $(date -u)"
  else echo "[test] $(basename $out) FAILED $(date -u)"; fi
}
export -f test_one
awk 'NR % 2 == 1' $R/test_jobs.txt | xargs -P 2 -L 1 bash -c 'test_one 0 "$@"' _ & Q0=$!
awk 'NR % 2 == 0' $R/test_jobs.txt | xargs -P 2 -L 1 bash -c 'test_one 1 "$@"' _ & Q1=$!
wait $Q0 $Q1

$PY rgb_baselines/wpsel.py summary | tee $R/WPSEL_SUMMARY.txt
echo "ALL DONE $(date -u)"
