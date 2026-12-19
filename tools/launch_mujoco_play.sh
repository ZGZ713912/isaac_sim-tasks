#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${MUJOCO_PYTHON:-/home/noir/miniconda3/envs/isaaclab6/bin/python}"

cd "$REPO_ROOT"

# Shorthand --model v23|v24|v25 support; all other --long options pass straight through.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      shift
      case "${1:-}" in
        v23|V23)
          EXTRA_ARGS+=(--onnx "/home/noir/Documents/workspace/RMCS/rmcs_ws/src/rmcs_rl/models/wheel_leg/V23_motion_jump.onnx")
          ;;
        v24|V24)
          EXTRA_ARGS+=(--onnx "/home/noir/Documents/workspace/RMCS/rmcs_ws/src/rmcs_rl/models/wheel_leg/V24_split_pd_step_down.onnx")
          ;;
        v25|V25)
          EXTRA_ARGS+=(--onnx "/home/noir/Documents/workspace/RMCS/rmcs_ws/src/rmcs_rl/models/wheel_leg/V25_coupled_real2sim_20000.onnx")
          ;;
        *)
          echo "Unknown --model '${1:-}' (expected v23, v24, or v25; or pass --onnx <path>)" >&2
          exit 2
          ;;
      esac
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

exec "$PYTHON_BIN" "$REPO_ROOT/scripts/play_v25_mujoco.py" "${EXTRA_ARGS[@]}"
