#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${MIRROR_PYTHON:-/home/noir/miniconda3/envs/isaacsim6/bin/python}"

cd "$REPO_ROOT"

HAS_SOURCE=0
for arg in "$@"; do
  case "$arg" in
    --url|--url=*|--replay|--replay=*|--demo|--help|-h)
      HAS_SOURCE=1
      break
      ;;
  esac
done

if [[ $HAS_SOURCE -eq 0 ]]; then
  exec "$PYTHON_BIN" "$REPO_ROOT/scripts/view_wheel_leg_live.py" --url "ws://127.0.0.1:8765" "$@"
else
  exec "$PYTHON_BIN" "$REPO_ROOT/scripts/view_wheel_leg_live.py" "$@"
fi
