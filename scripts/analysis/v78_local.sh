#!/usr/bin/env bash
# Usage from the repository root with one action per invocation.
set -euo pipefail
source scripts/runtime_env.sh
export PYTHONPATH="$PWD/scripts/analysis:$PWD/runtime/training:$PWD/scripts:$PYTHONPATH"
export TRITON_F32_DEFAULT=ieee OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
key=$1
arm=$2
action=$3
fraction=$4
case "$key" in
    granite) model=assets/models/granite-4.1-3b ;;
    qwen) model=assets/models/Qwen3-4B ;;
    deepseek) model=assets/models/DeepSeek-R1-Distill-Qwen-1.5B ;;
    olmo) model=assets/models/Olmo-3-7B-Instruct ;;
    *) exit 2 ;;
esac
root=outputs/step_6_summary/v77/$key
folder=$root/$arm
case "$action" in
    update[12])
        stage=${action:6}
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        args=("$folder/step$stage.pt" "$model") ;;
    pilot|second) args=("$root/$action.json" "$folder/model1" --tokenizer "$model") ;;
    eval) args=("$root/eval.json" "$folder/model2" --tokenizer "$model") ;;
    student.result) args=("$folder/student.json" "$folder/model1") ;;
    teacher.result) args=("$folder/teacher.json" "assets/models/Qwen3.5-35B-A3B") ;;
    *) exit 2 ;;
esac
test ! -e "$folder/$action.json"
python -u "${V78_WORKERS:-scripts/analysis}/v77_worker.py" "${args[@]}" "$folder/$action.json" --fraction "$fraction"
