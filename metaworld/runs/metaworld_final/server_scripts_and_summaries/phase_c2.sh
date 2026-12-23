#!/usr/bin/env bash
# Phase C: new tasks (ours, no_zk, scratch) and sequential baselines (finetune, replay), seeds 0-2,
# Base: R1 10 + KL 0.03 (GAN loss kept); the same settings for every skill/baseline.
# then the keep-out modifier (ours, no_zk) at the end, then the summary table.
# Resources: both GPUs only inside the night window (in_window) and when the server is free
# (server_free: 1-min load < 24, both GPUs > 50% free memory); otherwise GPU 0 only. At most 6
# single-thread jobs run at once (< 32 cores).
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
RUN=runs/metaworld_r1_skl01
SET="run_dir=$RUN train_base.lam_kl=0.03 train_base.r1_gamma=10 train_skill.lam_kl=0.1 train_skill.r1_gamma=10"
server_free() {
  awk '{exit !($1 < 24)}' /proc/loadavg || return 1
  $PY -W ignore -c "import torch,sys; sys.exit(0 if all(torch.cuda.mem_get_info(i)[0] > 0.5*torch.cuda.mem_get_info(i)[1] for i in range(2)) else 1)" 2>/dev/null
}
in_window() { h=$(date -u +%H); h=$((10#$h)); [ "$h" -ge 20 ] || [ "$h" -lt 2 ]; }
gpu_for() { if in_window && server_free; then echo $(( $1 % 2 )); else echo 0; fi; }

echo "[phase C2] start $(date -u)"
i=0
for s in 0 1 2; do
  for st in new seq; do
    CUDA_VISIBLE_DEVICES=$(gpu_for $i) $PY scripts/run_experiments.py --config configs/metaworld.yaml \
      --seeds $s --stages $st eval --set $SET > logs/r2_${st}_seed$s.log 2>&1 &
    i=$((i + 1))
  done
done
wait
echo "[phase C2] new+seq done $(date -u)"

for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$(gpu_for $s) $PY scripts/run_experiments.py --config configs/metaworld.yaml \
    --seeds $s --stages modifier eval --set $SET > logs/r2_modifier_seed$s.log 2>&1 &
done
wait
echo "[phase C2] modifier done $(date -u)"

$PY scripts/summarize.py $RUN > logs/summary_r2.txt 2>&1
grep -lE "Traceback|Error" logs/r2_*_seed*.log && echo "[phase C2] ERRORS in the logs above"
echo "[phase C2] ALL DONE $(date -u)"
