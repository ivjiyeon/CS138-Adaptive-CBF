#!/usr/bin/env bash
# run_diagnostics.sh - policy-independent checks of the task pool and the curriculum signal (no GPU, ~3 minutes).
#
# Usage (from the project root, login node is fine):
#   bash run_diagnostics.sh                                   # uses runs/experiments/dim2 (LAYOUTS=50 for a quick run)
#   bash run_diagnostics.sh runs/parallel/project/dim2 cbf cbf_adaptive   # other runs: <runs_dir> <reference> <challenger>
#
# Writes results/diagnosis/task_pool_diagnosis.md (feasibility ceiling, path tortuosity, learning-free baseline,
# difficulty-score informativeness, realized sampling mix, statistical power) and
# results/diagnosis/sample_efficiency.md (AUC, steps to 50 % success, final success with Welch tests).
set -euo pipefail
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PYTHON="${PYTHON:-python}"
LAYOUTS="${LAYOUTS:-200}"
RUNS_DIR="${1:-runs/parallel/project/dim2}"
REFERENCE="${2:-cbf}"
CHALLENGER="${3:-cbf_learnability}"

mkdir -p results/diagnosis
"${PYTHON}" -m src.diagnostics.diagnose_task_pool --layouts "${LAYOUTS:-200}" --runs_dir "${RUNS_DIR}" \
    --methods "${REFERENCE}" "${CHALLENGER}" --output results/diagnosis/task_pool_diagnosis.md
"${PYTHON}" -m src.diagnostics.sample_efficiency_report --runs_dir "${RUNS_DIR}" --methods "${REFERENCE}" "${CHALLENGER}" \
    --level 0.5 --output results/diagnosis/sample_efficiency.md
echo "Wrote results/diagnosis/task_pool_diagnosis.md and results/diagnosis/sample_efficiency.md"
