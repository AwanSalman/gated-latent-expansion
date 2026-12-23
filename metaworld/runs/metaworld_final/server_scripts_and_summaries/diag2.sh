#!/usr/bin/env bash
# Seed-0 diagnostics, all 4 new tasks: skill KL {0.1, 0.3} x latent-recovery weight {0.5 default, 2.0}; two keep-out variants.
set -u
cd /home/salman/dgn_metaworld
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
PY=.venv/bin/python; i=0
run() { CUDA_VISIBLE_DEVICES=$((i % 2)) $PY skill_diag.py "$@" > logs/diag_$1_$2_$3.log 2>&1 & i=$((i + 1)); }
for t in hammer push-wall faucet-close push-back; do
  for kl in 0.1 0.3; do
    [ -f runs/sweep_skill/skl$kl/ours/$t/results.json ] || run skl$kl $t ours train_skill.lam_kl=$kl
    run skl${kl}_lat2 $t ours train_skill.lam_kl=$kl train_skill.lam_lat=2.0
  done
done
run keep0.3_skl0.3 keepout ours train_skill.lam_keep=0.3 train_skill.lam_kl=0.3
run keep0.1_skl0.1 keepout ours train_skill.lam_keep=0.1 train_skill.lam_kl=0.1
wait
grep -h RESULT logs/diag_skl*_ours.log logs/diag_keep0.3_skl0.3*.log logs/diag_keep0.1_skl0.1*.log 2>/dev/null
grep -l Traceback logs/diag_*.log
echo "DIAG2 DONE"
