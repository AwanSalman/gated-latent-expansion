#!/usr/bin/env bash
# Demo-count sweep (proposal Q2: success vs number of demos) for ours and scratch, 10/25/50/100 demos,
# 4 new tasks, seeds 0-2, same settings as the final run.
# GPU 0 only, 24 single-thread jobs (< 32 cores).
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
RUN=runs/metaworld_r1_skl01
SET="run_dir=$RUN train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10"
echo "[sweep] start $(date -u)"
for s in 0 1 2; do for m in ours scratch; do for t in hammer push-wall faucet-close push-back; do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/run_experiments.py --config configs/metaworld.yaml --seeds $s \
    --stages sweep eval --sweep_methods $m --set $SET "tasks.new=[$t]" > logs/sweep_s${s}_${m}_$t.log 2>&1 &
done; done; done
wait
echo "[sweep] training+eval done $(date -u)"
$PY scripts/summarize.py $RUN > logs/summary_r2_sweep.txt 2>&1
grep -l Traceback logs/sweep_s*_*.log && echo "[sweep] ERRORS"
echo "[sweep] ALL DONE $(date -u)"
