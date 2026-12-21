#!/usr/bin/env bash
# Hold one allocation through the externally verified transitions. Exit on a missing receipt.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=local/v77
arm=u77_examples
folder="$root/granite/$arm"
model="$root"_natural/granite_model
run_panel() { bash "$root/v77_grid.sh" "$1" granite "$model" "$arm"; }
wait_for_file() {
    local file="$1" limit="$2"
    for ((i=0;i<limit;i++)); do
        [[ -s "$file" ]] && return
        sleep 2
    done
    echo "Missing $file" >&2
    exit 1
}
run_panel panel
wait_for_file "$folder/approved.sha256" 90
sha256sum -c "$folder/approved.sha256"
run_panel second
wait_for_file "$folder/student.json" 90
if [[ ! -f "$folder/student.result.json" ]]; then
    bash "$root/v77_grid.sh" "granite/$arm/student.json" "$folder/model1" "granite/$arm/student.result.json" .81
fi
wait_for_file "$folder/step2.pt" 180
run_panel finish
