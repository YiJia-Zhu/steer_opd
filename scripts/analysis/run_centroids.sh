#!/usr/bin/env bash
# Run from the repository root. Reuse P1 teacher references and, by default,
# its SphVMF step 24 student. CENTROID_OUTPUT selects an independent run.
set -e
source scripts/runtime_env.sh
export PYTHONPATH="$PWD/src:$PWD/runtime/training:$PWD/.runtime/easysteer-plugin:$PYTHONPATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CENTROID_OUTPUT="${CENTROID_OUTPUT:-outputs/step_6_summary/dapo_v1/sphvmf_centroids}"
mkdir -p "$CENTROID_OUTPUT"
centroid_gpu_run() {
    local label="$1"
    shift
    .venv-opd/bin/python scripts/run_on_idle_gpus.py --gpu-ids 0 --wait-seconds 1800 \
        --run-dir "$CENTROID_OUTPUT/${label}_$(date +%Y%m%d_%H%M%S)" -- "$@"
}
for name in base v8 s8 v16 s16 v24; do
    if [[ ! -f "$CENTROID_OUTPUT/$name.json" ]]; then
        CUDA_VISIBLE_DEVICES="" .venv-opd/bin/python scripts/analysis/centroid_sample.py "$name" --export-only
        centroid_gpu_run "$name" .venv-opd/bin/python scripts/analysis/centroid_sample.py "$name"
    fi
done
CUDA_VISIBLE_DEVICES="" .venv-opd/bin/python scripts/analysis/centroid_data.py grade
for name in teacher base v8 s8 v16 s16 v24 s24; do
    if [[ ! -f "$CENTROID_OUTPUT/${name}_means.pt" ]]; then
        centroid_gpu_run teacher .venv-easysteer/bin/python scripts/analysis/centroid_data.py capture
        break
    fi
done
CUDA_VISIBLE_DEVICES="" .venv-opd/bin/python scripts/analysis/centroid_summary.py
