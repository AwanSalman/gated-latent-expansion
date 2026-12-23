#!/bin/bash
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
for t in waypoint keepout; do
  echo "[$t] start $(date)"
  /usr/bin/time -f "[$t] wall %e s" .venv/bin/python -m rgb_cube.data --task $t --out data/$t --workers 24 2>&1 | grep -vE "libEGL|^$|warn"
done
echo "ALL DONE $(date)"
