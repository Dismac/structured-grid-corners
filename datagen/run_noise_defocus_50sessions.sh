#!/usr/bin/env bash
set -euo pipefail

TASK_DATAGEN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_ISAAC_PYTHON="${ISAAC_SIM_PYTHON_SH:-isaac-sim/python.sh}"
if [[ ! -x "$TASK_ISAAC_PYTHON" ]]; then
  echo "Isaac Sim python.sh is not executable: $TASK_ISAAC_PYTHON" >&2
  exit 1
fi
export ISAAC_SIM_PYTHON_SH="$TASK_ISAAC_PYTHON"
exec "$TASK_ISAAC_PYTHON" "$TASK_DATAGEN_DIR/run_noise_defocus.py" "$@"
