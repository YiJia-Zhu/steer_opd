#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
.venv-opd/bin/python -u "${V78_WORKERS:-local/v77}/v78_resident.py"
