#!/usr/bin/env bash
# Diagnostics on seed 0: (a) skill KL weight for 'ours' on two new tasks; (b) keep-loss weight for the modifier.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python; i=0
run() { CUDA_VISIBLE_DEVICES=$((i % 2)) $PY skill_diag.py "$@" > logs/diag_$1_$2_$3.log 2>&1 & i=$((i + 1)); }
for t in hammer push-wall; do
  run skl0.1 $t ours train_skill.lam_kl=0.1
  run skl0.3 $t ours train_skill.lam_kl=0.3
  run skl1.0 $t ours train_skill.lam_kl=1.0
done
run keep0.1 keepout ours train_skill.lam_keep=0.1
run keep0 keepout ours train_skill.lam_keep=0.0
run keep0.1_skl0.3 keepout ours train_skill.lam_keep=0.1 train_skill.lam_kl=0.3
wait
grep -h RESULT logs/diag_*.log
echo "DIAG1 DONE"
