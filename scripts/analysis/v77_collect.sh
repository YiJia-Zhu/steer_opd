#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID"
export TRITON_F32_DEFAULT=ieee
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
folder=local/v77_natural
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv-opd/bin/python -u "$folder/v77_collect.py" "$folder/$1.json" "$2"
