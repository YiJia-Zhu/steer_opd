#!/usr/bin/env bash
# Resume the two arms of the controlled quick test only after the five-way test.
set -euo pipefail
export PROJECTION_OUTPUT="${PROJECTION_OUTPUT:-$PWD/outputs/step_6_summary/dapo_v1/sphvmf_projection}"
D=$PROJECTION_OUTPUT
R=scripts/analysis/projection/run.sh
test -s "$D/validation.json"
echo "$$" > "$D/quick.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$D/quick.exit"; exit "$rc"' EXIT
for arm in project orig; do
  test -s "$D/quick1_$arm/ready.json"
  name=train18_$arm
  if ! test -s "$D/quick2_$arm/ready.json"; then
    echo "$(date -Iseconds) step 2 rollout $arm"
    bash "$R" sample "$arm"
    bash "$R" cpu prepare "$name"
    echo "$(date -Iseconds) teacher $arm"
    bash "$R" teacher "$name"
    bash "$R" cpu advantages "$name"
    echo "$(date -Iseconds) update $arm"
    bash "$R" update "$name" "$arm"
  fi
done
for arm in project orig; do
  echo "$(date -Iseconds) bare student evaluation $arm"
  bash "$R" evaluate "$arm"
done
bash "$R" cpu compare
echo "$(date -Iseconds) finished"
