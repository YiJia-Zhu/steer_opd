#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
export RT_CORE_GPU_LEASE="$SLURM_JOB_ID"
export TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
folder=local/v77
nvidia-smi --query-gpu=name,memory.total --format=csv
run_worker() {
    .venv-opd/bin/python -u "$folder/v77_worker.py" "$folder/$1" "$2" "$folder/$3" --fraction "$4" "${@:5}"
}
if [[ "$1" == verify ]]; then
    shift
    while (( $# )); do
        key=$1
        model=$2
        if [[ ! -f "$folder/$key/initial186/pilot.json" ]]; then
            run_worker "$key/pilot.json" "$model" "$key/initial186/pilot.json" .83
        fi
        if [[ ! -f "$folder/$key/sensitivity/geometry.json" ]]; then
            .venv-opd/bin/python -u "$folder/v77_gradient.py" "$folder/$key/sensitivity" "$model" --fraction .91
        fi
        shift 2
    done
elif [[ "$1" == geometry ]]; then
    shift
    while (( $# )); do
        .venv-opd/bin/python -u "$folder/v77_gradient.py" "$folder/$1" "$2" --fraction .91
        shift 2
    done
elif [[ "$1" == prepare ]]; then
    key=$2
    model=$3
    if [[ ! -f "$folder/$key/student.result.json" ]]; then
        run_worker "$key/student.json" "$model" "$key/student.result.json" .81
    fi
    if [[ ! -f "$folder/$key/initial/pilot.json" ]]; then
        run_worker "$key/pilot.json" "$model" "$key/initial/pilot.json" .83
    fi
elif [[ "$1" == panel ]]; then
    key=$2
    model=$3
    shift 3
    for arm in "$@"; do
        dest=$key/$arm
        if [[ ! -f "$folder/$dest/update1.json" ]]; then
            run_worker "$dest/step1.pt" "$model" "$dest/update1.json" .91
        fi
        if [[ ! -f "$folder/$dest/pilot.json" ]]; then
            run_worker "$key/pilot.json" "$folder/$dest/model1" "$dest/pilot.json" .83 --tokenizer "$model"
        fi
    done
elif [[ "$1" == second ]]; then
    key=$2
    model=$3
    shift 3
    for arm in "$@"; do
        dest=$key/$arm
        if [[ ! -f "$folder/$dest/second.json" ]]; then
            run_worker "$key/second.json" "$folder/$dest/model1" "$dest/second.json" .83 --tokenizer "$model"
        fi
    done
elif [[ "$1" == finish ]]; then
    key=$2
    model=$3
    shift 3
    for arm in "$@"; do
        dest=$key/$arm
        if [[ ! -f "$folder/$dest/update2.json" ]]; then
            run_worker "$dest/step2.pt" "$model" "$dest/update2.json" .91
        fi
        if [[ ! -f "$folder/$dest/eval.json" ]]; then
            run_worker "$key/eval.json" "$folder/$dest/model2" "$dest/eval.json" .83 --tokenizer "$model"
        fi
    done
else
    run_worker "$@"
fi
