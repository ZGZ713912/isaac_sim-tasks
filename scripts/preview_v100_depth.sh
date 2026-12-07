#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$task_root/scripts/resolve_isaac_python.sh"
task_mode="gui"
for task_argument in "$@"; do
    if [[ "$task_argument" == "--headless" ]]; then task_mode="offline"; fi
done
if [[ "$task_mode" == "gui" && -z "${WHEELED_RL_PYTHON:-}" && -x "$HOME/miniconda3/envs/isaaclab/bin/python" ]]; then
    export WHEELED_RL_PYTHON="$HOME/miniconda3/envs/isaaclab/bin/python"
fi
wheeled_resolve_python "$@"
export OMNI_KIT_ACCEPT_EULA=YES
export OPENBLAS_NUM_THREADS=1
cd -- "$task_root"
exec "$task_python" "$task_root/scripts/preview_v100_depth.py" "$@"
