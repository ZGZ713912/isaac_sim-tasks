#!/usr/bin/env bash
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=YES
export OPENBLAS_NUM_THREADS=1
exec /home/noir/miniconda3/envs/isaaclab/bin/python -u /home/noir/Documents/workspace/isaac_wheeled_rl_train/scripts/play_v28_rmuc2027.py "$@"
