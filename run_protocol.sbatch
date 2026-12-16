#!/bin/bash
# SLURM job array for the sparse-only vs. curriculum protocol: 2 policies x NUM_SEEDS (default 5) seeds = 10 runs.

#SBATCH --job-name=cbfrl_protocol
#SBATCH --array=0-9
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|h100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

# ---------------------------------------------------------------- environment setup
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

# ---------------------------------------------------------------- how to run
#   mkdir -p logs runs
#   sbatch run_protocol.sbatch                                  # 2D
#   sbatch --export=ALL,SPACE_DIM=3 run_protocol.sbatch         # 3D
# Outputs go to runs/protocol/dim<D>/<policy>/seed<N>/. When all 6 tasks have finished, create the
# protocol report, comparison figures, per-run evaluation and trajectory figures (results/protocol/...):
#   bash analyze_runs.sh runs/protocol/dim2

SPACE_DIM="${SPACE_DIM:-2}"
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi
TOTAL_STEPS="${TOTAL_STEPS:-${DEFAULT_STEPS}}"   # identical for both policies
EVAL_EVERY="${EVAL_EVERY:-10}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
SAFETY="${SAFETY:-cbf}"
STAGE3_CURRICULUM="${STAGE3_CURRICULUM:-adaptive}"   # adaptive (default) or fixed = easy-to-hard stages

# task 0-2: sparse_only seeds 0-2, task 3-5: curriculum seeds 0-2
NUM_SEEDS="${NUM_SEEDS:-5}"
if [ "${SLURM_ARRAY_TASK_ID}" -lt "${NUM_SEEDS}" ]; then POLICY="sparse_only"; else POLICY="curriculum"; fi
SEED=$(( SLURM_ARRAY_TASK_ID % NUM_SEEDS ))

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${POLICY}, seed ${SEED}, ${SPACE_DIM}D"

python run_protocol.py --mode train --policy "${POLICY}" --seed "${SEED}" \
    --space_dim "${SPACE_DIM}" --safety "${SAFETY}" --stage3_curriculum "${STAGE3_CURRICULUM}" \
    --total_steps "${TOTAL_STEPS}" --eval_every "${EVAL_EVERY}" --eval_episodes "${EVAL_EPISODES}" \
    --final_episodes 200

echo "Done."
