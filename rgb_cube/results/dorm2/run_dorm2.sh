#!/bin/bash
# DoRM follow-ups, GPU 1 (EVAL_GPU) only, core and memory limits via gate.sh.
# 1) alpha selection on development resets: Waypoint dev (final step; Waypoint saves only the final step) for all 4
#    DoRM variants; Keepout dev scores come from select_ckpt (best step per variant).
# 2) 2 extra seeds of DoRM + context, alpha = 1 (Waypoint 1044/2044, Keepout 1043/2043; same seeds as other methods),
#    then test evaluations, Keepout checkpoint selection (steps 1500/3000/4500 on the dev resets) and 3-seed summary.
set -u
cd ~/dgn_rgb
source gate.sh
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 \
       PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
R=runs/baselines/dorm2
B=models/base.pt
mkdir -p $R logs
echo "[start] $(date -u)"
succ() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['successes'])" $1/summary.json 2>/dev/null || echo -1; }
wait_for 8 12
echo "[train] starting with $(used) cores in use, limit $(limit) $(date -u)"
train_one() {  # name task seed
  local name=$1 task=$2 seed=$3
  if CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.train --method dorm --dorm-alpha 1.0 --dorm-context --seed $seed \
       --task $task --data data/$task --out $R/$name --base $B --device cuda --batch 8 > logs/train_dorm2_$name.log 2>&1
  then echo "[train] $name done $(date -u)"; else echo "[train] $name FAILED $(date -u)"; fi
}
export -f train_one; export PY R B EVAL_GPU
printf "dormctx_a1_waypoint_s1 waypoint 1044\ndormctx_a1_waypoint_s2 waypoint 2044\ndormctx_a1_keepout_s1 keepout 1043\ndormctx_a1_keepout_s2 keepout 2043\n" \
  | xargs -P 4 -L 1 bash -c 'train_one "$@"' _ > logs/run_dorm2_train.log 2>&1 &
TRAIN=$!
# --- 1) alpha selection on Waypoint development resets (runs while the seeds train) ---
for v in dorm_a1 dorm_a01 dormctx_a1 dormctx_a01; do
  wait_for 14 10
  CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.develop --task waypoint --base $B \
    --checkpoint runs/baselines/dorm/${v}_waypoint/inference.pt --workers 14 --out $R/dev/${v}_waypoint > logs/dev_dorm2_${v}_waypoint.log 2>&1
  echo "[alpha-dev] ${v} waypoint dev $(succ $R/dev/${v}_waypoint)/128 $(date -u)"
done
$PY - <<'PY' > $R/ALPHA_SELECT.txt
import json, pathlib
def s(p):
    f = pathlib.Path(p) / "summary.json"
    return json.loads(f.read_text())["successes"] if f.exists() else None
lines = ["DoRM alpha selection on development resets (/128, disjoint from test panels).",
         "Waypoint: final step. Keepout: best of steps 1500/3000/4500 (select_ckpt).", ""]
for ctx in ("dorm", "dormctx"):
    row = {}
    for a in ("a1", "a01"):
        v = f"{ctx}_{a}"
        wp = s(f"runs/baselines/dorm2/dev/{v}_waypoint")
        kp = max(x for x in (s(f"runs/baselines/select/dev/{v}_step{st}") for st in (1500, 3000, 4500)) if x is not None)
        row[a] = (wp, kp)
        lines.append(f"{v:12s} waypoint dev={wp}  keepout dev (best step)={kp}")
    pick = {t: max(("a1", "a01"), key=lambda a: (row[a][i], a == "a1")) for i, t in enumerate(("waypoint", "keepout"))}
    lines.append(f"  -> selected alpha for {ctx}: waypoint {pick['waypoint']}, keepout {pick['keepout']}  (a1 = 1.0, a01 = 0.1)")
    lines.append("")
print("\n".join(lines))
PY
cat $R/ALPHA_SELECT.txt
wait $TRAIN
cat logs/run_dorm2_train.log
echo "[train] all done $(date -u)"
# --- 2) evaluations of the extra seeds ---
for n in dormctx_a1_waypoint_s1 dormctx_a1_waypoint_s2 dormctx_a1_keepout_s1 dormctx_a1_keepout_s2; do
  t=waypoint; [[ $n == *keepout* ]] && t=keepout
  wait_for 14 12
  CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task $t --device cuda --workers 14 --base $B \
    --checkpoint $R/$n/inference.pt --out $R/eval/$n > logs/eval_dorm2_$n.log 2>&1
  echo "[eval] $n final $(succ $R/eval/$n)/256 $(date -u)"
done
for n in dormctx_a1_keepout_s1 dormctx_a1_keepout_s2; do
  best=-1; sel=0; devs=""
  for st in 1500 3000 4500; do
    wait_for 14 12
    CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_baselines.develop --task keepout --base $B \
      --checkpoint $R/$n/step_$(printf %06d $st).pt --workers 14 --out $R/dev/${n}_step$st > logs/dev_dorm2_${n}_$st.log 2>&1
    s=$(succ $R/dev/${n}_step$st); devs="$devs $s"
    if [ $s -ge $best ]; then best=$s; sel=$st; fi
  done
  if [ $sel != 4500 ]; then
    wait_for 14 12
    CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY -m rgb_cube.benchmark evaluate --task keepout --device cuda --workers 14 --base $B \
      --checkpoint $R/$n/step_$(printf %06d $sel).pt --out $R/eval/${n}_step$sel > logs/eval_dorm2_${n}_sel.log 2>&1
    selt=$(succ $R/eval/${n}_step$sel)
  else selt=$(succ $R/eval/$n); fi
  echo "[select] $n dev(1500/3000/4500)=[$devs ] selected=$sel test=$selt/256 $(date -u)"
done
$PY - <<'PY' > $R/DORM2_SUMMARY.txt
import json, pathlib, statistics as st, re
def s(p):
    f = pathlib.Path(p) / "summary.json"
    return json.loads(f.read_text())["successes"] if f.exists() else None
def sel(n):
    for line in pathlib.Path("logs/run_dorm2.log").read_text().splitlines():
        m = re.search(rf"\[select\] {n} .*test=(-?\d+)/256", line)
        if m: return int(m.group(1))
wp = [s("runs/baselines/dorm/eval/dormctx_a1_waypoint")] + [s(f"runs/baselines/dorm2/eval/dormctx_a1_waypoint_s{i}") for i in (1, 2)]
kp = [s("runs/baselines/dorm/eval/dormctx_a1_keepout")] + [s(f"runs/baselines/dorm2/eval/dormctx_a1_keepout_s{i}") for i in (1, 2)]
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
