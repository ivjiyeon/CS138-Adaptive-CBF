#!/usr/bin/env bash
# Submit the broad experiment (5 methods x 10 seeds) and, after it, the two mix-matched controls.
#   bash submit_all.sh            # 2D
#   SPACE_DIM=3 bash submit_all.sh
# afterany (not afterok): a failed adaptive seed only makes its own control task fail.
set -euo pipefail
mkdir -p logs runs
SPACE_DIM="${SPACE_DIM:-2}"
experiments_job=$(sbatch --parsable --export=ALL,SPACE_DIM="${SPACE_DIM}" run_experiments.sbatch)
experiments_job="${experiments_job%%;*}"
controls_job=$(sbatch --parsable --dependency=afterany:"${experiments_job}" \
    --export=ALL,SPACE_DIM="${SPACE_DIM}" run_controls.sbatch)
echo "experiments: ${experiments_job}   controls (after experiments): ${controls_job%%;*}"
echo "When both are done:  bash analyze_runs.sh runs/experiments/dim${SPACE_DIM}"
