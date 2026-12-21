#!/usr/bin/env bash
# First-batch diagnostic only. No new model checkpoints on the scoring host.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
for key in "$@"; do
    case "$key" in
        granite) student="$HOME/data/huggingface_models/granite-4.1-3b" ;;
        qwen) student=assets/models/Qwen3-4B ;;
        *) exit 2 ;;
    esac
    folder=local/v77/$key/u77_read
    for role in student teacher; do
        if [[ "$role" == student ]]; then
            model="$student"
            fraction=.83
        else
            model=assets/models/Qwen3.5-35B-A3B
            fraction=.96
        fi
        if [[ ! -f "$folder/$role.result.json" ]]; then
            .venv-opd/bin/python -u local/v77/v77_worker.py "$folder/$role.json" "$model" \
                "$folder/$role.result.json" --fraction "$fraction"
        fi
    done
done
