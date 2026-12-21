#!/bin/bash
# SLURM job array: 3 methods x 10 seeds = 30 independent runs of train_parallel.py (parallel environments).
# Methods: 0 cbf   1 cbf_fixed   2 cbf_adaptive
# Task index = SEED * 3 + METHOD_INDEX. For 10 seeds use --array=0-29.
#
# Submit (from the project root):
#   mkdir -p logs runs
#   STAGE_VARIANT=v6 sbatch --array=0-39 run_parallel_experiments.sbatch  # includes V5 reference
#   sbatch run_parallel_experiments.sbatch                                   # project reward settings
#   sbatch --export=ALL,REWARD_PRESET=paper run_parallel_experiments.sbatch  # paper settings -> runs/parallel/paper_v4_staged/
#   sbatch --export=ALL,SPACE_DIM=3,EXTRA_FLAGS="--policy_memory" run_parallel_experiments.sbatch          # 3D
#   sbatch --array=0-2 run_parallel_experiments.sbatch                       # seed 0 only
#   sbatch --array=0-29 run_parallel_experiments.sbatch                      # 10 seeds
#   sbatch --export=ALL,NUM_ENVS=1024,ROLLOUT_HORIZON=8 run_parallel_experiments.sbatch   # more parallel envs
#
# Outputs: runs/parallel/<REWARD_PRESET><RUN_TAG>/dim<D>/<method>/seed<N>/  (model.pt, metrics.csv, train_losses.csv,
# final_evaluation.csv/.txt). Afterwards (login node):
#
#   bash analyze_runs.sh runs/parallel/project_v4_staged/dim2
# PPO policy inference and optimization run on the allocated GPU; NumPy vectorized environments stay on CPU.
# TODO: edit the partition / account lines and the environment setup block for your cluster.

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
SPACE_DIM="${SPACE_DIM:-2}"                      # 2 or 3
REWARD_PRESET="${REWARD_PRESET:-project}"        # project | paper
NUM_ENVS="${NUM_ENVS:-256}"                      # parallel environments (PPO batch = NUM_ENVS * ROLLOUT_HORIZON)
ROLLOUT_HORIZON="${ROLLOUT_HORIZON:-32}"
if [ "${SPACE_DIM}" = "2" ]; then DEFAULT_STEPS=2000000; else DEFAULT_STEPS=1000000; fi
TOTAL_STEPS="${TOTAL_STEPS:-${DEFAULT_STEPS}}"   # environment steps per run
EVAL_EVERY="${EVAL_EVERY:-20}"                   # PPO updates between evaluations (20 * 8192 = every ~164k steps)
EVAL_EPISODES="${EVAL_EPISODES:-10}"             # episodes per category per evaluation during training
FINAL_EVAL_EPISODES="${FINAL_EVAL_EPISODES:-200}"  # episodes per category in the final evaluation table
STAGE_VARIANT="${STAGE_VARIANT:-v4}"
RUN_TAG="${RUN_TAG:-_${STAGE_VARIANT}_staged}"                           # suffix of the output folder, e.g. _imit0
EXTRA_FLAGS="${EXTRA_FLAGS:---policy_memory --structured_fraction 0.5}"                   # any extra train_parallel.py flags
DEVICE="${DEVICE:-cuda}"                          # set DEVICE=cpu to run PPO on CPU instead

NUM_METHODS=3
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))

# Method index -> run name and train_parallel.py flags
case "${METHOD_INDEX}" in
  0) RUN_NAME="cbf";               METHOD_FLAGS="--safety cbf --curriculum uniform" ;;
  1) RUN_NAME="cbf_fixed";  METHOD_FLAGS="--safety cbf --curriculum fixed" ;;
  2) RUN_NAME="cbf_adaptive"; METHOD_FLAGS="--safety cbf --curriculum adaptive" ;;
esac

# IDs 0..29 keep the original three-arm mapping. Add a V5 control for V6.
if (( SLURM_ARRAY_TASK_ID >= 30 )); then
    if [[ "$STAGE_VARIANT" != v6 ]] || (( SLURM_ARRAY_TASK_ID >= 40 )); then
        echo "Tasks 30..39 are reserved for the V6 study's V5 reference" >&2
        exit 1
    fi
    SEED=$((SLURM_ARRAY_TASK_ID - 30))
    RUN_NAME=cbf_adaptive_v5
    METHOD_FLAGS="--safety cbf --curriculum adaptive"
    EXTRA_FLAGS="$EXTRA_FLAGS --certify_eval_routes"
    STAGE_VARIANT=v5
fi

OUTPUT_DIR="runs/parallel/${REWARD_PRESET}${RUN_TAG}/dim${SPACE_DIM}/${RUN_NAME}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME}, seed ${SEED}, ${SPACE_DIM}D, preset ${REWARD_PRESET}"
echo "Output directory: ${OUTPUT_DIR}"

# ---------------------------------------------------------------- train + final evaluation
python -m src.train_parallel --staged_pool --stage_variant "${STAGE_VARIANT}" ${METHOD_FLAGS} ${EXTRA_FLAGS} \
    --device "${DEVICE}" \
    --reward_preset "${REWARD_PRESET}" \
    --num_envs "${NUM_ENVS}" \
    --rollout_horizon "${ROLLOUT_HORIZON}" \
    --space_dim "${SPACE_DIM}" \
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
