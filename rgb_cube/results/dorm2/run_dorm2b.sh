#!/bin/bash
# Parallel version of run_dorm2.sh's evaluation phase.
# Stream A on GPU 0: 4 test evaluations; stream B on GPU 1:
# Keepout dev selection (steps 1500/3000/4500) for the 2 new seeds, then selected-step tests. Cap 48 cores.
set -u
cd ~/dgn_rgb
source gate.sh
export LIMIT=48
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/dorm2
B=models/base.pt
echo "[start] $(date -u)"
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" $1/summary.json 2>/dev/null || echo -1; }
test_one() {  # gpu name checkpoint out task
  EVAL_GPU=$1 wait_for 14 12
  CUDA_VISIBLE_DEVICES=$1 $PY -m rgb_cube.benchmark evaluate --task $5 --device cuda --workers 14 --base $B \
    --checkpoint $3 --out $4 > logs/eval_dorm2_$2.log 2>&1
}
(
  for n in dormctx_a1_waypoint_s1 dormctx_a1_waypoint_s2 dormctx_a1_keepout_s1 dormctx_a1_keepout_s2; do
    t=waypoint; [[ $n == *keepout* ]] && t=keepout
    test_one 0 $n $R/$n/inference.pt $R/eval/$n $t
    echo "[eval] $n final $(succ $R/eval/$n)/256 $(date -u)"
  done
) &
A=$!
(
  for n in dormctx_a1_keepout_s1 dormctx_a1_keepout_s2; do
    best=-1; sel=0; devs=""
    for st in 1500 3000 4500; do
      EVAL_GPU=1 wait_for 14 12
      CUDA_VISIBLE_DEVICES=1 $PY -m rgb_baselines.develop --task keepout --base $B \
        --checkpoint $R/$n/step_$(printf %06d $st).pt --workers 14 --out $R/dev/${n}_step$st > logs/dev_dorm2_${n}_$st.log 2>&1
      s=$(succ $R/dev/${n}_step$st); devs="$devs $s"
      if [ $s -ge $best ]; then best=$s; sel=$st; fi
    done
    echo "$sel" > $R/dev/${n}_selected
    if [ $sel != 4500 ]; then
      test_one 1 ${n}_sel $R/$n/step_$(printf %06d $sel).pt $R/eval/${n}_step$sel keepout
      echo "[select] $n dev(1500/3000/4500)=[$devs ] selected=$sel test=$(succ $R/eval/${n}_step$sel)/256 $(date -u)"
    else
      echo "[select] $n dev(1500/3000/4500)=[$devs ] selected=4500 (test = final) $(date -u)"
    fi
  done
) &
wait $A $!
$PY - <<'PY' > $R/DORM2_SUMMARY.txt
import json, pathlib, statistics as st
R = "runs/baselines/dorm2"
def s(p):
    f = pathlib.Path(p) / "summary.json"
    return json.loads(f.read_text())["successes"] if f.exists() else None
def sel(n):
    step = int(pathlib.Path(f"{R}/dev/{n}_selected").read_text())
    return s(f"{R}/eval/{n}") if step == 4500 else s(f"{R}/eval/{n}_step{step}")
wp = [s("runs/baselines/dorm/eval/dormctx_a1_waypoint")] + [s(f"{R}/eval/dormctx_a1_waypoint_s{i}") for i in (1, 2)]
kp = [s("runs/baselines/dorm/eval/dormctx_a1_keepout")] + [s(f"{R}/eval/dormctx_a1_keepout_s{i}") for i in (1, 2)]
ks = [140] + [sel(f"dormctx_a1_keepout_s{i}") for i in (1, 2)]   # seed 0 selected step = 4500 (select_ckpt)
f = lambda v: f"{v}  mean {st.mean(v):.1f} (sd {st.stdev(v):.1f})" if None not in v else f"{v}"
print("DoRM + context, alpha = 1, 3 seeds (Waypoint 44/1044/2044, Keepout 43/1043/2043), test /256")
print(f"waypoint final          {f(wp)}")
print(f"keepout  final          {f(kp)}")
print(f"keepout  selected step  {f(ks)}")
print("compare: ours waypoint 181.0 (18.1); keepout final 145.0 (27.2), selected 175.7 (8.6)")
PY
cat $R/DORM2_SUMMARY.txt
echo "ALL DONE $(date -u)"
