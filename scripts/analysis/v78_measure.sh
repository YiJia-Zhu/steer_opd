#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
for key in "$@"; do
    case "$key" in
        granite) model="$HOME/data/huggingface_models/granite-4.1-3b" ;;
        qwen) model=assets/models/Qwen3-4B ;;
        *) exit 2 ;;
    esac
    folder=local/v77/$key/u78_shared
    if [[ ! -f "$folder/divergence_geometry1.json" ]]; then
        .venv-opd/bin/python -u local/v77/v78_measure.py "$folder/step1.pt" "$model"
    fi
done
