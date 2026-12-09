#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$task_root/scripts/resolve_isaac_python.sh"
if [[ -z "${WHEELED_RL_PYTHON:-}" && -x "$HOME/miniconda3/envs/isaaclab/bin/python" ]]; then
    export WHEELED_RL_PYTHON="$HOME/miniconda3/envs/isaaclab/bin/python"
fi
wheeled_resolve_python "$@"
export OMNI_KIT_ACCEPT_EULA=YES
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
cd -- "$task_root"
exec "$task_python" "$task_root/scripts/play_wheelbipe.py" "$@"
