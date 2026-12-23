#!/bin/bash
cd ~/dgn_rgb
export PYTHONPATH=$HOME/dgn_rgb/preload MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 ALLOW_SOFTWARE_GL=1
echo "[base] start $(date -u)"
/usr/bin/time -f "[base] wall %e s" .venv/bin/python -m rgb_cube.data --task base --out data/base --workers 28 2>&1 | grep -vE "libEGL|^$|warn|Warning|from stable|EGL|OpenGL|cArguments|baseOperation|err =|result =|^\s*[<)(]"
echo "ALL DONE $(date -u)"
