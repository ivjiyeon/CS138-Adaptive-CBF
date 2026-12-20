#!/bin/bash
# SLURM job array: 3 methods x 10 seeds = 30 independent training runs.
#
# Submit (from the project root):
#   mkdir -p logs runs
#   sbatch run_experiments.sbatch                          # 2D
#   sbatch --export=ALL,SPACE_DIM=3 run_experiments.sbatch # 3D
#   sbatch --array=0-2 run_experiments.sbatch              # seed 0 only
#   sbatch --array=0-29 run_experiments.sbatch             # 10 seeds
#
# Outputs go to runs/experiments/dim<D>/<method>/seed<N>/. When the jobs have finished, create all
# evaluation figures, trajectory visualizations and comparison plots (in results/experiments/...) with:
#   bash analyze_runs.sh runs/experiments/dim2
#
# PPO policy inference and optimization run on the allocated GPU; NumPy environment simulation stays on CPU.
# TODO: edit the partition / account lines and the environment setup block for your cluster.

#SBATCH --job-name=cbfrl
#SBATCH --array=0-29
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
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

# ---------------------------------------------------------------- experiment settings
SPACE_DIM="${SPACE_DIM:-2}"            # 2 or 3 (override with --export=ALL,SPACE_DIM=3)
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi  # 2D was still improving at 1M
TOTAL_STEPS="${TOTAL_STEPS:-${DEFAULT_STEPS}}"  # environment steps per run
EVAL_EVERY="${EVAL_EVERY:-10}"         # PPO updates between evaluations
EVAL_EPISODES="${EVAL_EPISODES:-10}"   # episodes per category per evaluation
DEVICE="${DEVICE:-cuda}"               # set DEVICE=cpu to run PPO on CPU instead

NUM_METHODS=3
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))

# Method index -> run name and train.py flags
case "${METHOD_INDEX}" in
  0) RUN_NAME="rl";                 METHOD_FLAGS="--safety none --curriculum uniform" ;;
  1) RUN_NAME="cbf";                METHOD_FLAGS="--safety cbf --curriculum uniform" ;;
  2) RUN_NAME="cbf_adaptive";       METHOD_FLAGS="--safety cbf --curriculum adaptive" ;;
  # 3) RUN_NAME="cbf_adaptive_pref"; METHOD_FLAGS="--safety cbf --curriculum adaptive --adaptive_safety" ;;
esac

OUTPUT_DIR="runs/experiments/dim${SPACE_DIM}/${RUN_NAME}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME}, seed ${SEED}, ${SPACE_DIM}D"
echo "Output directory: ${OUTPUT_DIR}"

# ---------------------------------------------------------------- train + final evaluation
python -m src.legacy.train ${METHOD_FLAGS} \
    --space_dim "${SPACE_DIM}" \
    --device "${DEVICE}" \
    --seed "${SEED}" \
    --total_steps "${TOTAL_STEPS}" \
    --eval_every "${EVAL_EVERY}" \
    --eval_episodes "${EVAL_EPISODES}" \
    --out "${OUTPUT_DIR}"

# Final per-category table (filter on/off, seen and held-out) saved next to the model.
# final_evaluation.csv is read by the comparison plots. Figures, LaTeX tables and trajectory
# visualizations are created afterwards by analyze_runs.sh (in results/experiments/...).
python -m src.evaluate --checkpoint "${OUTPUT_DIR}/model.pt" --episodes 200 \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" \
    --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"

echo "Done."
