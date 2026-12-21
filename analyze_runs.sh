#!/usr/bin/env bash
# Compare all three methods using the evaluation CSVs saved by the job array.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
exec "${PYTHON:-python}" -m src.analyze_results "$@"
