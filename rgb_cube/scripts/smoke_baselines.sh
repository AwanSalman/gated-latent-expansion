#!/bin/bash
# Smoke test of the RGB baselines: tiny training runs + 4-case evaluations (GPU 0).
set -e
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore
PY=.venv/bin/python
F='libEGL|^$|warn|Warning|from stable|EGLError|OpenGL|cArguments|baseOperation|err =|result =|^\s*[<)(]'
rm -rf runs/smoke_ft runs/smoke_tail runs/smoke_seq runs/smoke_eval_*; mkdir -p runs/smoke_specs
for m in finetune tail; do
  $PY -m rgb_baselines.train --method $m --task waypoint --data data/smoke_waypoint --out runs/smoke_${m/finetune/ft} \
      --base models/base.pt --device cuda --steps 30 --batch 8 2>&1 | grep -E '"step": 30' | cut -c1-120
done
$PY - <<'PY'
import torch
ft = torch.load("runs/smoke_ft/inference.pt", map_location="cpu", weights_only=False)
tail = torch.load("runs/smoke_tail/inference.pt", map_location="cpu", weights_only=False)
print("ft adapter", {k: ft["info"]["adapter_config"][k] for k in ("finetune_base", "no_new_latent")})
print("tail adapter", {k: tail["info"]["adapter_config"][k] for k in ("finetune_base", "no_new_latent")})
base = torch.load("models/base.pt", map_location="cpu", weights_only=False)["model"]
diff = max((ft["model"]["actor.active_backbone." + k[10:]] - v).abs().max().item() for k, v in base.items() if k.startswith("generator."))
same = max((ft["model"]["actor.base." + k[10:]] - v).abs().max().item() for k, v in base.items() if k.startswith("generator."))
print(f"ft generator change {diff:.2e} (should be > 0); frozen reference change {same:.2e} (should be 0)")
PY
ev() { $PY -m rgb_cube.benchmark evaluate --device cuda --workers 4 --limit 4 "$@" 2>&1 | grep -E '"(task|successes|trials)"' | tr -d '\n'; echo; }
echo "ft waypoint:";  ev --task waypoint --base models/base.pt --checkpoint runs/smoke_ft/inference.pt --out runs/smoke_eval_ft
echo "tail waypoint:"; ev --task waypoint --base models/base.pt --checkpoint runs/smoke_tail/inference.pt --out runs/smoke_eval_tail
echo '{"mode": "shared_generator", "skill": "runs/smoke_ft/inference.pt", "skill_base": "models/base.pt"}' > runs/smoke_specs/forget.json
echo "ft base forgetting:"; ev --task base --policy rgb_baselines.policy:build --checkpoint runs/smoke_specs/forget.json --out runs/smoke_eval_forget
$PY -m rgb_baselines.export_base --skill runs/smoke_ft/inference.pt --base models/base.pt --out runs/smoke_ft/base_after.pt
$PY -m rgb_baselines.train --method finetune --task keepout --data data/keepout --out runs/smoke_seq \
    --base runs/smoke_ft/base_after.pt --device cuda --steps 30 --batch 8 2>&1 | grep -E '"step": 30' | cut -c1-120
echo "seq keepout:"; ev --task keepout --base runs/smoke_ft/base_after.pt --checkpoint runs/smoke_seq/inference.pt --out runs/smoke_eval_seqk
echo '{"mode": "skill", "skill": "runs/smoke_ft/inference.pt", "skill_base": "models/base.pt", "backbone_from": "runs/smoke_seq/inference.pt", "backbone_base": "runs/smoke_ft/base_after.pt"}' > runs/smoke_specs/seqw.json
echo "seq waypoint after keepout:"; ev --task waypoint --policy rgb_baselines.policy:build --checkpoint runs/smoke_specs/seqw.json --out runs/smoke_eval_seqw
echo '{"mode": "shared_generator", "skill": "runs/smoke_seq/inference.pt", "skill_base": "runs/smoke_ft/base_after.pt"}' > runs/smoke_specs/seqbase.json
echo "seq base forgetting:"; ev --task base --policy rgb_baselines.policy:build --checkpoint runs/smoke_specs/seqbase.json --out runs/smoke_eval_seqb
echo SMOKE DONE
