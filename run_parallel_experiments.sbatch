#!/bin/bash
# SLURM job array: 4 methods x 10 seeds = 40 independent runs of train_parallel.py (parallel environments).
# Methods: 0 rl   1 cbf   2 cbf_adaptive   3 cbf_learnability
# Task index = SEED * 4 + METHOD_INDEX. For 10 seeds use --array=0-39.
#
# Submit (from the project root):
#   mkdir -p logs runs
#   sbatch run_parallel_experiments.sbatch                                   # project reward settings (recommended)
#   sbatch --export=ALL,REWARD_PRESET=paper run_parallel_experiments.sbatch  # paper Table II settings (see DIAGNOSIS.md: stalls)
#   sbatch --export=ALL,SPACE_DIM=3 run_parallel_experiments.sbatch          # 3D
#   sbatch --array=0-3 run_parallel_experiments.sbatch                       # seed 0 only
#   sbatch --array=0-39 run_parallel_experiments.sbatch                      # 10 seeds
#   sbatch --export=ALL,NUM_ENVS=1024,ROLLOUT_HORIZON=8 run_parallel_experiments.sbatch   # more parallel envs
#   sbatch --export=ALL,RUN_TAG=_imit0,EXTRA_FLAGS="--filter_imitation_coef 0" run_parallel_experiments.sbatch
#
# Outputs: runs/parallel/<REWARD_PRESET><RUN_TAG>/dim<D>/<method>/seed<N>/  (model.pt, metrics.csv, train_losses.csv,
# final_evaluation.csv/.txt). Afterwards (login node):
#   bash analyze_runs.sh runs/parallel/project/dim2
#   python sample_efficiency_report.py --runs_dir runs/parallel/project/dim2 --methods cbf cbf_adaptive cbf_learnability rl
#
# PPO policy inference and optimization run on the allocated GPU; NumPy vectorized environments stay on CPU.
# TODO: edit the partition / account lines and the environment setup block for your cluster.

#SBATCH --job-name=cbfrl_par
#SBATCH --array=0-39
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
source .venv/bin/activate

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
RUN_TAG="${RUN_TAG:-}"                           # suffix of the output folder, e.g. _imit0
EXTRA_FLAGS="${EXTRA_FLAGS:-}"                   # any extra train_parallel.py flags
DEVICE="${DEVICE:-cuda}"                          # set DEVICE=cpu to run PPO on CPU instead

NUM_METHODS=4
METHOD_INDEX=$(( SLURM_ARRAY_TASK_ID % NUM_METHODS ))
SEED=$(( SLURM_ARRAY_TASK_ID / NUM_METHODS ))

# Method index -> run name and train_parallel.py flags
case "${METHOD_INDEX}" in
  0) RUN_NAME="rl";                 METHOD_FLAGS="--safety none --curriculum uniform" ;;
  1) RUN_NAME="cbf";                METHOD_FLAGS="--safety cbf --curriculum uniform" ;;
  2) RUN_NAME="cbf_adaptive";       METHOD_FLAGS="--safety cbf --curriculum adaptive" ;;
  3) RUN_NAME="cbf_learnability";   METHOD_FLAGS="--safety cbf --curriculum learnability" ;;
  # 4) RUN_NAME="cbf_adaptive_pref"; METHOD_FLAGS="--safety cbf --curriculum adaptive --adaptive_safety" ;;
esac

OUTPUT_DIR="runs/parallel/${REWARD_PRESET}${RUN_TAG}/dim${SPACE_DIM}/${RUN_NAME}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: ${RUN_NAME}, seed ${SEED}, ${SPACE_DIM}D, preset ${REWARD_PRESET}"
echo "Output directory: ${OUTPUT_DIR}"

# ---------------------------------------------------------------- train + final evaluation
python train_parallel.py ${METHOD_FLAGS} ${EXTRA_FLAGS} \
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
python evaluate.py --checkpoint "${OUTPUT_DIR}/model.pt" --episodes "${FINAL_EVAL_EPISODES}" \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" \
    --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"

echo "Done."
