#!/bin/bash
# Start the jobs detached (each in its own process group = its pid); record pids.
cd ~/dgn_rgb
for job in run_dorm_eval.sh run_div.sh run_wpdiv.sh; do
  setsid nohup bash $job > logs/${job%.sh}.log 2>&1 < /dev/null &
  echo $! > logs/${job%.sh}.pid
done
setsid nohup .venv/bin/python rgb_baselines/select_ckpt.py >> logs/select_ckpt.log 2>&1 < /dev/null &
echo $! > logs/select_ckpt.pid
