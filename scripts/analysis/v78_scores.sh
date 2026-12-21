#!/usr/bin/env bash
# The second rollout has been independently graded and frozen on the local host.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
key=$1
arm=$2
role=${3:-both}
case "$role" in
    student|teacher|both) ;;
    *) exit 2 ;;
esac
dir=local/v77/$key/$arm
nvidia-smi --query-gpu=name,memory.total --format=csv
worker=local/v77/v77_worker.py
test -s "$dir/second.json" && test -s "$dir/update1.json" || exit 1
if [[ "$role" != teacher && ! -f "$dir/student.result.json" ]]; then
    .venv-opd/bin/python -u "$worker" "$dir/student.json" "$dir/model1" "$dir/student.result.json" --fraction .83
fi
if [[ "$role" != student && ! -f "$dir/teacher.result.json" ]]; then
    .venv-opd/bin/python -u "$worker" "$dir/teacher.json" assets/models/Qwen3.5-35B-A3B "$dir/teacher.result.json" --fraction .96
fi
