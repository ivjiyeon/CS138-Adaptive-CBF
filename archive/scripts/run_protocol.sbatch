#!/bin/bash
# SLURM job array for the two-stage protocol: one task per seed (default 5), each task runs stage 1 (sparse only)
# and then stage 2 (adaptive curriculum continued from the stage-1 policy of the same seed) sequentially.

#SBATCH --job-name=cbfrl_protocol
#SBATCH --array=0-4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|h100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

# ---------------------------------------------------------------- environment setup
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

# ---------------------------------------------------------------- how to run
#   mkdir -p logs runs
#   sbatch run_protocol.sbatch                                  # 2D
#   sbatch --export=ALL,SPACE_DIM=3 run_protocol.sbatch         # 3D
# Outputs go to runs/protocol/dim<D>/<sparse_only|curriculum>/seed<N>/. When all tasks have finished, create the
# protocol report, comparison figures, per-run evaluation and trajectory figures (results/protocol/...):
#   bash analyze_runs.sh runs/protocol/dim2

SPACE_DIM="${SPACE_DIM:-2}"
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi
STAGE1_STEPS="${STAGE1_STEPS:-${DEFAULT_STEPS}}"   # stage 1: sparse only
STAGE2_STEPS="${STAGE2_STEPS:-${DEFAULT_STEPS}}"   # stage 2: ADDITIONAL steps with the curriculum
EVAL_EVERY="${EVAL_EVERY:-10}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
SAFETY="${SAFETY:-cbf}"
STAGE2_CURRICULUM="${STAGE2_CURRICULUM:-adaptive}"   # adaptive (default) or fixed = easy-to-hard stages

SEED="${SLURM_ARRAY_TASK_ID}"
echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: seed ${SEED}, ${SPACE_DIM}D, stage 1 then stage 2"

COMMON_FLAGS="--seed ${SEED} --space_dim ${SPACE_DIM} --safety ${SAFETY} \
    --stage1_steps ${STAGE1_STEPS} --stage2_steps ${STAGE2_STEPS} --stage2_curriculum ${STAGE2_CURRICULUM} \
    --eval_every ${EVAL_EVERY} --eval_episodes ${EVAL_EPISODES} --final_episodes 200"

python -m src.legacy.run_protocol --mode train --policy sparse_only ${COMMON_FLAGS}   # stage 1
python -m src.legacy.run_protocol --mode train --policy curriculum  ${COMMON_FLAGS}   # stage 2 (warm start from stage 1)

echo "Done."
