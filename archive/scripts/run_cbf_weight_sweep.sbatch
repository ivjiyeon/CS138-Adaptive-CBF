#!/bin/bash
# SLURM job array: sweep of the CBF reward weight (and the filter-imitation loss) for plain uniform CBF-RL, to find a
# reward balance that does not stall. 4 weights x 2 imitation settings x 3 seeds = 24 runs, each ~15-30 minutes.
# Task index = ((SEED * 2) + IMITATION_INDEX) * 4 + WEIGHT_INDEX.
#
# Why: the paper uses a CBF weight 5x the full-speed progress reward; this project uses 0.5x. With the paper's balance
# the policy stalls short of the goal (DIAGNOSIS.md, section 5). This sweep (project reward preset, units of
# `--cbf_reward_weight`: 0.5 = project default, 5 = paper ratio) shows where the balance breaks and whether the
# imitation loss helps.
#
# Submit (from the project root):
#   mkdir -p logs runs
#   sbatch run_cbf_weight_sweep.sbatch
# Results: runs/sweep/w<weight>_imit<coef>/seed<N>/. Compare them with
#   python -m src.diagnostics.sample_efficiency_report --runs_dir runs/sweep --methods w0.5_imit0.5 w1_imit0.5 w2_imit0.5 w5_imit0.5 \
#       w0.5_imit0 w1_imit0 w2_imit0 w5_imit0
#
# TODO: edit the partition / account lines and the environment setup block for your cluster.

#SBATCH --job-name=cbfw_sweep
#SBATCH --array=0-23
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|h100|a100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
##SBATCH --partition=cpu   # CPU-only alternative (replace the three gpu lines above)

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

cd "${SLURM_SUBMIT_DIR}"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

TOTAL_STEPS="${TOTAL_STEPS:-2000000}"
NUM_ENVS="${NUM_ENVS:-256}"
FINAL_EVAL_EPISODES="${FINAL_EVAL_EPISODES:-100}"

WEIGHTS=(0.5 1 2 5)
IMITATION_COEFS=(0.5 0)
WEIGHT_INDEX=$(( SLURM_ARRAY_TASK_ID % 4 ))
IMITATION_INDEX=$(( (SLURM_ARRAY_TASK_ID / 4) % 2 ))
SEED=$(( SLURM_ARRAY_TASK_ID / 8 ))
WEIGHT="${WEIGHTS[${WEIGHT_INDEX}]}"
IMITATION="${IMITATION_COEFS[${IMITATION_INDEX}]}"

OUTPUT_DIR="runs/sweep/w${WEIGHT}_imit${IMITATION}/seed${SEED}"
mkdir -p "${OUTPUT_DIR}"
echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: cbf_reward_weight=${WEIGHT}, filter_imitation_coef=${IMITATION}, seed ${SEED}"

python -m src.train_parallel --safety cbf --curriculum uniform --reward_preset project \
    --cbf_reward_weight "${WEIGHT}" --filter_imitation_coef "${IMITATION}" \
    --num_envs "${NUM_ENVS}" --total_steps "${TOTAL_STEPS}" --seed "${SEED}" \
    --eval_every 20 --eval_episodes 10 --out "${OUTPUT_DIR}"

python -m src.evaluate --checkpoint "${OUTPUT_DIR}/model.pt" --episodes "${FINAL_EVAL_EPISODES}" \
    --output_csv "${OUTPUT_DIR}/final_evaluation.csv" --skip_figures \
    > "${OUTPUT_DIR}/final_evaluation.txt"
echo "Done."
