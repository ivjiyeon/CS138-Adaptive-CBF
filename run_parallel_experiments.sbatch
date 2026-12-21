#!/bin/bash
# SLURM job array: 3 methods x 10 seeds = 30 independent runs of train_parallel.py (parallel environments).
# Methods: 0 cbf   1 cbf_fixed   2 cbf_adaptive
# Task index = SEED * 3 + METHOD_INDEX. For 10 seeds use --array=0-29.
#
# mkdir -p logs && sbatch run_parallel_experiments.sbatch
# After all 30 jobs finish, run bash analyze_runs.sh
#SBATCH --job-name=cbfrl_par
#SBATCH --array=0-29
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|h100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# CPU-only alternative (replace the three gpu lines above):
##SBATCH --partition=cpu

set -euo pipefail

# ---------------------------------------------------------------- environment setup
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

# ---------------------------------------------------------------- experiment settings
SPACE_DIM=2
REWARD_PRESET=project
NUM_ENVS="${NUM_ENVS:-256}"                      # parallel environments (PPO batch = NUM_ENVS * ROLLOUT_HORIZON)
ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-32}"
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi
TOTAL_STEPS="${TOTAL_STEPS:-${DEFAULT_STEPS}}"   # environment steps per run
EVAL_EVERY="${EVAL_EVERY:-20}"                   # PPO updates between evaluations (20 * 8192 = every ~164k steps)
EVAL_EPISODES="${EVAL_EPISODES:-10}"             # episodes per category per evaluation during training
FINAL_EVAL_EPISODES="${FINAL_EVAL_EPISODES:-200}"  # episodes per category in the final evaluation table
DEVICE="${DEVICE:-cuda}"                          # set DEVICE=cpu to run PPO on CPU instead

NUM_METHODS=3
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))

# Method index -> run name and train_parallel.py flags
case "${METHOD_INDEX}" in
  0) RUN_NAME="cbf";               METHOD_FLAGS="--curriculum uniform" ;;
  1) RUN_NAME="cbf_fixed";  METHOD_FLAGS="--curriculum fixed" ;;
  2) RUN_NAME="cbf_adaptive"; METHOD_FLAGS="--curriculum adaptive" ;;
esac

if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= 30 )); then
    echo "Expected job index 0 through 29" >&2
    exit 1
fi
OUTPUT_DIR="runs/dim2/${RUN_NAME}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME}, seed ${SEED}, ${SPACE_DIM}D, preset ${REWARD_PRESET}"
echo "Output directory: ${OUTPUT_DIR}"

# ---------------------------------------------------------------- train + final evaluation
python -m src.train_parallel ${METHOD_FLAGS} \
    --device "${DEVICE}" \
    --num_envs "${NUM_ENVS}" \
    --rollout_horizon "${ROLLOUT_HORIZON}" \
    --seed "${SEED}" \
    --total_steps "${TOTAL_STEPS}" \
    --eval_every "${EVAL_EVERY}" \
    --eval_episodes "${EVAL_EPISODES}" \
    --out "${OUTPUT_DIR}"

# Final per-category table (filter on/off, seen and held-out); read by the comparison plots.
python -m src.evaluate --checkpoint "${OUTPUT_DIR}/model.pt" --episodes "${FINAL_EVAL_EPISODES}" \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" \
    --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"

echo "Done."
