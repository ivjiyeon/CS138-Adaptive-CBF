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
source .venv/bin/activate
PYTHON="${PYTHON:-python}"
LAYOUTS="${LAYOUTS:-200}"
RUNS_DIR="${1:-runs/experiments/dim2}"
REFERENCE="${2:-cbf}"
CHALLENGER="${3:-cbf_adaptive}"

mkdir -p results/diagnosis
"${PYTHON}" diagnose_task_pool.py --layouts "${LAYOUTS:-200}" --runs_dir "${RUNS_DIR}" \
    --methods "${REFERENCE}" "${CHALLENGER}" --output results/diagnosis/task_pool_diagnosis.md
"${PYTHON}" sample_efficiency_report.py --runs_dir "${RUNS_DIR}" --methods "${REFERENCE}" "${CHALLENGER}" rl \
    --level 0.5 --output results/diagnosis/sample_efficiency.md
echo "Wrote results/diagnosis/task_pool_diagnosis.md and results/diagnosis/sample_efficiency.md"
