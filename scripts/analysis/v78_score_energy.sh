#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for k in "$@"; do
    case "$k" in
        olmo) name=Olmo-3-7B-Instruct ;;
        granite) name=granite-4.1-3b ;;
        qwen) name=Qwen3-4B ;;
        deepseek) name=DeepSeek-R1-Distill-Qwen-1.5B ;;
        *) exit 2 ;;
    esac
    .venv-opd/bin/python -u local/v77/v78_score_energy.py "local/v77/$k" "$HOME/data/huggingface_models/$name"
done
