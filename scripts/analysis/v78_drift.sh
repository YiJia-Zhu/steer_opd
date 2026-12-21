#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
.venv-opd/bin/python -u local/v77/u78_half/drift/v78_drift.py local/v77/olmo \
    "$HOME/data/huggingface_models/Olmo-3-7B-Instruct" --fraction .80
