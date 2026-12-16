#!/bin/bash
# SLURM job array: 9 methods x 5 seeds = 45 independent training runs (use NUM_SEEDS=10 and
# --array=0-89 for the final paper numbers).
#
# Submit (from the project root):
#   mkdir -p logs runs
#   sbatch run_experiments.sbatch                          # 2D
#   sbatch --export=ALL,SPACE_DIM=3 run_experiments.sbatch # 3D
#   sbatch --array=0-8 run_experiments.sbatch              # seed 0 only
#   NUM_SEEDS=10 sbatch --array=0-89 run_experiments.sbatch # 10 seeds
#
# Outputs go to runs/experiments/dim<D>/<method>/seed<N>/. When the jobs have finished, create all
# evaluation figures, trajectory visualizations and comparison plots (in results/experiments/...) with:
#   bash analyze_runs.sh runs/experiments/dim2
#
# The environment is numpy and the networks are tiny, so CPUs are enough (no GPU needed).
# TODO: edit the partition / account lines and the environment setup block for your cluster.

#SBATCH --job-name=cbfrl
#SBATCH --array=0-44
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
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi  # 2D was still improving at 1M
TOTAL_STEPS="${TOTAL_STEPS:-${DEFAULT_STEPS}}"  # environment steps per run
EVAL_EVERY="${EVAL_EVERY:-10}"         # PPO updates between evaluations
EVAL_EPISODES="${EVAL_EPISODES:-10}"   # episodes per category per evaluation

NUM_METHODS=9
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))

# Method index -> run name and train.py flags
case "${METHOD_INDEX}" in
  0) RUN_NAME="rl";                 METHOD_FLAGS="--safety none --curriculum uniform" ;;
  1) RUN_NAME="cbf";                METHOD_FLAGS="--safety cbf --curriculum uniform" ;;
  2) RUN_NAME="cbf_fixed";          METHOD_FLAGS="--safety cbf --curriculum fixed" ;;
  3) RUN_NAME="cbf_adaptive";       METHOD_FLAGS="--safety cbf --curriculum adaptive" ;;
  4) RUN_NAME="cbf_adaptive_pref";  METHOD_FLAGS="--safety cbf --curriculum adaptive --adaptive_safety" ;;
  # Controls / ablations that make the comparison interpretable:
  5) RUN_NAME="cbf_static";         METHOD_FLAGS="--safety cbf --curriculum static --static_probabilities 0.10 0.10 0.25 0.25 0.30" ;;  # same hard-heavy mix, no adaptivity
  6) RUN_NAME="cbf_filter_only";    METHOD_FLAGS="--safety cbf --curriculum uniform --cbf_reward_weight 0" ;;                              # filter, no CBF reward
  8) RUN_NAME="cbf_adaptive_noimit"; METHOD_FLAGS="--safety cbf --curriculum adaptive --filter_imitation_coef 0" ;;                   # adaptive without the filter-imitation loss
  7) RUN_NAME="cbf_reward_only";    METHOD_FLAGS="--safety cbf_reward_only --curriculum uniform" ;;                                        # CBF reward, no filter in training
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
python evaluate.py --checkpoint "${OUTPUT_DIR}/model.pt" --episodes 200 \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" \
    --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"

echo "Done."
