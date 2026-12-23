# Resource gate (source it). Evaluations and new trainings go to EVAL_GPU (1).
# A job waits until our training threads + 14 cores per running evaluation stay within limit() (48 cores
# at night, 32 by day; set LIMIT to override) and the GPU has enough free memory (about 10 GB per
# evaluation with 14 workers).
EVAL_GPU=${EVAL_GPU:-1}
used() {
  local t=0 pid omp
  for pid in $(pgrep -f -- "-m rgb_baselines.train"); do
    omp=$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | sed -n 's/^OMP_NUM_THREADS=//p'); t=$((t + ${omp:-3}))
  done
  echo $((t + 14 * $(pgrep -fc -- "-m (rgb_cube.benchmark evaluate|rgb_baselines.develop|rgb_baselines.diversity|baselines.domain_expansion)")))
}
limit() { [ -n "${LIMIT:-}" ] && { echo $LIMIT; return; }; local h; h=$(date -u +%H); h=$((10#$h)); if [ $h -ge 2 ] && [ $h -lt 20 ]; then echo 32; else echo 48; fi; }
gpufree() {  # free GiB (integer) on GPU $1
  /home/salman/dgn_metaworld/.venv/bin/python -c "import torch;print(int(torch.cuda.mem_get_info($1)[0]/2**30))" 2>/dev/null || echo 0
}
wait_for() {  # cores gigabytes
  while [ $(( $(used) + $1 )) -gt $(limit) ] || [ $(gpufree $EVAL_GPU) -lt $2 ]; do sleep 60; done
}
