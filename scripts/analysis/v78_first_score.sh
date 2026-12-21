#!/usr/bin/env bash
# Recompute all first-batch candidates on the original student, then score them on the same GPU.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID" TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
student=$1
arm=$2
folder="local/v77/$student/$arm"
workers=${V78_WORKERS:?}
test ! -e "$folder/query1.result.pt"
test ! -e "$folder/update1.json"
test -s "$folder/choose1.pt"
export PYTHONPATH="$workers:${PYTHONPATH:-}"
.venv-opd/bin/python -u - "$student" "$folder" <<'PY'
from pathlib import Path
import sys
import torch
from v78_resident import layout
from v78_support_worker import collect

key, folder = sys.argv[1], Path(sys.argv[2])
packet = torch.load(folder/"choose1.pt", map_location="cpu", weights_only=True)
assert packet["step"] == 1 and packet["key"] == key
torch.set_num_threads(2)
collect(packet, layout(key), folder, .75)
PY
.venv-opd/bin/python -u "$workers/v78_support_teacher.py" --fraction "${V78_TEACHER_FRACTION:-.96}" \
    --offload "${V78_TEACHER_OFFLOAD:-0}" "$folder/query1.pt"
