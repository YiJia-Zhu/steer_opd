#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime_env.sh
base=scripts/analysis/projection
export PYTHONPATH="$PWD/$base:$PWD/scripts/analysis:$PWD/runtime/training:$PWD/.runtime/easysteer-plugin:$PYTHONPATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PROJECTION_OUTPUT="${PROJECTION_OUTPUT:-$PWD/outputs/step_6_summary/dapo_v1/sphvmf_projection}"
mkdir -p "$PROJECTION_OUTPUT"
env=opd
case "$1" in
  teacher) env=easysteer ;;
  cpu) shift; exec .venv-opd/bin/python "$base/$1.py" "${@:2}" ;;
esac
label="$1_${2:-default}_$(date +%Y%m%d_%H%M%S)"
.venv-opd/bin/python scripts/run_on_idle_gpus.py --gpu-ids 0 --wait-seconds 1800 --run-dir "$PROJECTION_OUTPUT/$label" -- ".venv-$env/bin/python" "$base/$1.py" "${@:2}"
