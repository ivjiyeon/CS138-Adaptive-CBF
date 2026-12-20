#!/usr/bin/env bash
# smoke_test.sh - 3-minute check that the installation works BEFORE submitting jobs: unit tests plus tiny training runs
# of every curriculum with parallel environments and a short evaluation.
#
# Usage (from the project root):  bash smoke_test.sh
set -euo pipefail
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
PYTHON="${PYTHON:-python}"
OUT="$(mktemp -d)"
echo "== unit tests =="
"${PYTHON}" -m unittest discover tests
for CURRICULUM in uniform fixed adaptive; do
  echo "== train_parallel.py --curriculum ${CURRICULUM} (tiny run) =="
  "${PYTHON}" -m src.train_parallel --staged_pool --safety cbf --curriculum "${CURRICULUM}" --reward_preset project --policy_memory --structured_fraction 0.5 \
      --num_envs 32 --rollout_horizon 16 --total_steps 20480 --eval_every 20 --eval_episodes 2 \
      --out "${OUT}/${CURRICULUM}"
done
echo "== evaluate.py on the last model =="
"${PYTHON}" -m src.evaluate --checkpoint "${OUT}/adaptive/model.pt" --episodes 5 --skip_figures | tail -n 12
echo "Smoke test passed (outputs in ${OUT})."
