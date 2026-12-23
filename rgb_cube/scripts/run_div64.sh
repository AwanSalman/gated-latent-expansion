#!/bin/bash
# Diversity term WITHOUT free bits at ours' rank 64, weights 1 and 3, tau 0.1, seed 43.
# Then checkpoint selection on the 128 development resets (steps 1500/3000/4500; ties -> later step), test + Keepout
# diversity check (64 scenes x 8 codes) of the selected step. Also selects for divabl/div3_nofb (rank 8).
# GPU 1 (EVAL_GPU), core and memory limits via gate.sh.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/div64
mkdir -p $R logs
echo "[start] $(date -u)"
wait_for 6 12
echo "[train] starting with $(used) cores in use, limit $(limit) $(date -u)"
train_one() {  # name weight
  local name=$1 w=$2
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.train --method ours --adapter-rank 64 --diversity-weight $w \
       --diversity-tau 0.1 --free-bits 0 --task keepout --data data/keepout --out $R/$name --base models/base.pt \
       --device cuda --batch 8 > logs/train_div64_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R EVAL_GPU
printf "div1_r64 1\ndiv3_r64 3\n" | xargs -P 2 -L 1 bash -c 'train_one "$@"' _
echo "[train] all done $(date -u)"
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" $1/summary.json 2>/dev/null || echo -1; }
for spec in div1_r64:$R/div1_r64 div3_r64:$R/div3_r64 div3_r8_nofb:runs/baselines/divabl/div3_nofb; do
  n=${spec%%:*}; run=${spec#*:}
  best=-1; sel=0; devs=""
  for st in 1500 3000 4500; do
    out=$R/dev/${n}_step$st
    wait_for 14 12
    CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.develop --task keepout --base models/base.pt \
      --checkpoint $run/step_$(printf %06d $st).pt --workers 14 --out $out > logs/dev_div64_${n}_$st.log 2>&1
    s=$(succ $out); devs="$devs $s"
    if [ $s -ge $best ]; then best=$s; sel=$st; fi
  done
  echo "[dev] $n dev(1500/3000/4500)=[$devs ] selected=$sel $(date -u)"
  ck=$run/step_$(printf %06d $sel).pt
  wait_for 14 12
  CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task keepout --device cuda --workers 14 --base models/base.pt \
    --checkpoint $ck --out $R/test/${n}_step$sel > logs/test_div64_$n.log 2>&1
  echo "[test] $n step $sel: $(succ $R/test/${n}_step$sel) /256 $(date -u)"
  wait_for 14 12
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU OMP_NUM_THREADS=1 $PY -m rgb_baselines.diversity --model ${n}_step$sel=$ck --scenes 64 --codes 8 \
       --workers 14 --out $R/diversity_${n}_step$sel.json > logs/diversity_div64_$n.log 2>&1
  then echo "[diversity] $n $(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps(list(d.values())[0]))" $R/diversity_${n}_step$sel.json)"
  else echo "[diversity] $n FAILED $(date -u)"; fi
done
echo "ALL DONE $(date -u)"
