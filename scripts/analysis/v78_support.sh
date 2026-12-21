#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
nvidia-smi --query-gpu=name,memory.total --format=csv
case "$1" in
    student) worker=v78_support_worker.py ;;
    teacher) worker=v78_support_teacher.py ;;
    *) exit 2 ;;
esac
shift
.venv-opd/bin/python -u "local/v77/$worker" "$@"
