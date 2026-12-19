#!/usr/bin/env bash
# smoke_test.sh - 3-minute check that the installation works BEFORE submitting jobs: unit tests plus tiny training runs
# of every curriculum with parallel environments and a short evaluation.
#
# Usage (from the project root):  bash smoke_test.sh
set -euo pipefail
source .venv/bin/activate
PYTHON="${PYTHON:-python}"
OUT="$(mktemp -d)"
echo "== unit tests =="
"${PYTHON}" -m unittest discover tests
for CURRICULUM in uniform adaptive learnability; do
  echo "== train_parallel.py --curriculum ${CURRICULUM} (tiny run) =="
  "${PYTHON}" train_parallel.py --safety cbf --curriculum "${CURRICULUM}" --reward_preset project \
      --num_envs 32 --rollout_horizon 16 --total_steps 20480 --eval_every 20 --eval_episodes 2 \
      --out "${OUT}/${CURRICULUM}"
done
echo "== evaluate.py on the last model =="
"${PYTHON}" evaluate.py --checkpoint "${OUT}/learnability/model.pt" --episodes 5 --skip_figures | tail -n 12
echo "Smoke test passed (outputs in ${OUT})."
