#!/usr/bin/env bash
# Run from the repository root. Use a fresh PROJECTION_OUTPUT for a new experiment.
set -euo pipefail
R=scripts/analysis/projection/run.sh
bash "$R" cpu selfcheck
bash "$R" sample base
bash "$R" sample s16
bash "$R" cpu prepare base s16 diag train17
bash "$R" teacher train17
bash "$R" cpu audit
bash "$R" teacher extra
bash "$R" cpu advantages train17
bash "$R" update train17
bash "$R" cpu results
