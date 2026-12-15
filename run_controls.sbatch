#!/bin/bash
# SLURM job array: the two "same sample mix" controls x 10 seeds = 20 runs.
#   cbf_mix_static  samples categories with the overall episode mix of cbf_adaptive/seed<N>
#   cbf_mix_replay  replays cbf_adaptive/seed<N>'s sampling probabilities over training progress
# Both read runs/experiments/dim<D>/cbf_adaptive/seed<N>/train_losses.csv, so they must start
# after run_experiments.sbatch has finished (submit_all.sh sets the dependency).
#
# Submit (from the project root):
#   mkdir -p logs runs
#   sbatch --dependency=afterany:<experiments job id> run_controls.sbatch
#   sbatch --export=ALL,SPACE_DIM=3 run_controls.sbatch    # 3D
#   bash submit_all.sh                                     # submits both arrays with the dependency
#
# Outputs go to runs/experiments/dim<D>/<method>/seed<N>/. When the jobs have finished, create all
# evaluation figures, trajectory visualizations and comparison plots (in results/experiments/...) with:
#   bash analyze_runs.sh runs/experiments/dim2
#
# The environment is numpy and the networks are tiny, so CPUs are enough (no GPU needed).
# TODO: edit the partition / account lines and the environment setup block for your cluster.

#SBATCH --job-name=cbfrl_controls
#SBATCH --array=0-19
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
# TODO: replace with your cluster's way of activating Python with torch + gymnasium, e.g.
#   module load python/3.11
#   source ~/venvs/cbfrl/bin/activate
# or
#   module load anaconda3 && conda activate cbfrl
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate

# ---------------------------------------------------------------- experiment settings
SPACE_DIM="${SPACE_DIM:-2}"            # 2 or 3 (override with --export=ALL,SPACE_DIM=3)
TOTAL_STEPS="${TOTAL_STEPS:-2500000}"  # environment steps per run (2-3M; 1M was too short)
EVAL_EVERY="${EVAL_EVERY:-10}"         # PPO updates between evaluations
EVAL_EPISODES="${EVAL_EPISODES:-10}"   # episodes per category per log-evaluation (learning curves)
FINAL_EPISODES="${FINAL_EPISODES:-200}" # episodes per category and filter setting in the final evaluation

NUM_METHODS=2
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))
ADAPTIVE_RUN="runs/experiments/dim${SPACE_DIM}/cbf_adaptive/seed${SEED}"
if [ ! -f "${ADAPTIVE_RUN}/train_losses.csv" ]; then
    echo "Missing ${ADAPTIVE_RUN}/train_losses.csv: run cbf_adaptive seed ${SEED} first." >&2
    exit 1
fi

case "${METHOD_INDEX}" in
  0) RUN_NAME="cbf_mix_static";  METHOD_FLAGS="--safety cbf --curriculum static --mix_from ${ADAPTIVE_RUN}" ;;
  1) RUN_NAME="cbf_mix_replay";  METHOD_FLAGS="--safety cbf --curriculum replay --mix_from ${ADAPTIVE_RUN}" ;;
esac

OUTPUT_DIR="runs/experiments/dim${SPACE_DIM}/${RUN_NAME}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME}, seed ${SEED}, ${SPACE_DIM}D"
echo "Output directory: ${OUTPUT_DIR}"

# ---------------------------------------------------------------- train + final evaluation
python train.py ${METHOD_FLAGS} \
    --space_dim "${SPACE_DIM}" \
    --seed "${SEED}" \
    --total_steps "${TOTAL_STEPS}" \
    --eval_every "${EVAL_EVERY}" \
    --eval_episodes "${EVAL_EPISODES}" \
    --out "${OUTPUT_DIR}"

# Final per-category table (filter on/off, seen and held-out) saved next to the model.
# final_evaluation.csv is read by the comparison plots. Figures, LaTeX tables and trajectory
# visualizations are created afterwards by analyze_runs.sh (in results/experiments/...).
python evaluate.py --checkpoint "${OUTPUT_DIR}/model.pt" --episodes "${FINAL_EPISODES}" \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" \
    --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"

echo "Done."
