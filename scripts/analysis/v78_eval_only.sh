#!/usr/bin/env bash
# Evaluate a fully verified local update on one allocated remote GPU.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
key=$1
arm=$2
tokenizer=$3
root=local/v77
d="$root/$key/$arm"
test ! -e "$d/eval.json"
sha256sum -c "$d/verified.sha256"
.venv-opd/bin/python -u "$root/v77_worker.py" "$root/$key/eval.json" "$d/model2" "$d/eval.json" \
    --tokenizer "$tokenizer" --fraction .83
