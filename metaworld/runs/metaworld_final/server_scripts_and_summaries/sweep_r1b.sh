#!/usr/bin/env bash
# Candidate R1 10 / KL 0.03 on seeds 1-2, plus three nearby settings on seed 0.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python
i=0; rows=()
launch() {  # name seed gamma kl
  local n=$1 s=$2 g=$3 kl=$4
  rows+=("$n:$s")
  ( CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scripts/run_experiments.py --config configs/metaworld.yaml --seeds $s \
      --stages base eval --set run_dir=runs/sweep_base/$n train_base.lam_kl=$kl train_base.r1_gamma=$g \
      > logs/sweep_${n}_s$s.log 2>&1 \
    && $PY base_modes.py runs/sweep_base/$n/seed$s/base/model.pt logs/modes_${n}_s$s.json > logs/modes_${n}_s$s.log 2>&1 ) &
  i=$((i + 1))
}
launch r1_10_kl0.03 1 10 0.03
launch r1_10_kl0.03 2 10 0.03
launch r1_30_kl0.03 0 30 0.03
launch r1_10_kl0.02 0 10 0.02
launch r1_30_kl0.02 0 30 0.02
wait
for r in "${rows[@]}"; do n=${r%%:*}; s=${r##*:}
  echo "$n seed$s | MT10-50 $(python3 -c "import json;print(round(json.load(open('runs/sweep_base/$n/seed$s/base/results.json'))['old_success_mean'],3))" 2>/dev/null) | $(grep MEAN logs/modes_${n}_s$s.log)"
done
echo "R1B DONE"
