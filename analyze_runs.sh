#!/usr/bin/env bash
# analyze_runs.sh - run evaluation, visualization and comparison plots for finished training runs.
#
# Usage (from the project root):
#   bash analyze_runs.sh runs/parallel/project_v4_staged/dim2  # final comparison and per-run figures
#   bash analyze_runs.sh all                              # every run below runs/
#   bash analyze_runs.sh runs/protocol/dim2               # one dimension folder of the protocol
#   bash analyze_runs.sh runs/experiments                 # all dimensions of the broad experiment
#   bash analyze_runs.sh runs/experiments/dim2/cbf_adaptive/seed0   # a single run
#
# The results folder MIRRORS the runs folder, e.g.
#   runs/protocol/dim2/sparse_only/seed0/model.pt  ->  results/protocol/dim2/sparse_only/seed0/
#   runs/protocol/dim2                              ->  results/protocol/dim2/   (comparison figures)
#
# For every model.pt found it creates (per run):
#   eval_<run>.png / .tex          evaluation bar charts (CBF filter off vs. on) and LaTeX table
#   policy_<run>_trajectories.png  trained-policy trajectories on several categories
#   policy_<run>_safety_timeseries.png   clearance / CBF margin / filter intervention over time
# and for every dim<N> folder (once, in the mirrored dim<N> folder):
#   runs/experiments/...  comparison plots: learning curves, losses, generalization, filter gap, ...
#                         available CBF-RL comparisons include continuous learnability runs
#   runs/protocol/...     the protocol report (Markdown + CSV), comparison figure and the same plots
#
# Options:
#   --include-v5           include the optional cbf_adaptive_v5 reference in staged comparisons
#   --aggregate-only       compare seed0 through seed9 for cbf, cbf_fixed and cbf_adaptive from CSVs
#   --episodes N           evaluation episodes per category (default 200)
#   --seed N               layout seed of the trajectory figures (default 0)
#   --categories "a b c"   categories drawn in the trajectory figure (default "dense dense_noisy heldout_dense")
#   --force-eval           run the evaluation episodes again even if final_evaluation.csv exists
#                          (default: reuse the CSV written by the sbatch job and only redraw figures)
#   --skip-eval            do not create the per-run evaluation figures / tables
#   --skip-visualization   do not create the trained-policy trajectory figures
#   --skip-plots           do not create the comparison plots / protocol report
#   -h, --help             show this help
#
# Set PYTHON=/path/to/python to use a specific interpreter.

set -u
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

PYTHON="${PYTHON:-python}"
EPISODES=200
SEED=0
CATEGORIES="dense dense_noisy heldout_dense"
FORCE_EVAL=0
SKIP_EVAL=0
SKIP_VISUALIZATION=0
SKIP_PLOTS=0
AGGREGATE_ONLY=0
methods=(cbf cbf_fixed cbf_adaptive)
TARGET=""

print_usage() {
    sed -n '2,/^# Set PYTHON/p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --episodes)           EPISODES="$2"; shift 2 ;;
        --seed)               SEED="$2"; shift 2 ;;
        --categories)         CATEGORIES="$2"; shift 2 ;;
        --force-eval)         FORCE_EVAL=1; shift ;;
        --skip-eval)          SKIP_EVAL=1; shift ;;
        --skip-visualization) SKIP_VISUALIZATION=1; shift ;;
        --include-v5)         methods=(cbf cbf_fixed cbf_adaptive_v5 cbf_adaptive); shift ;;
        --aggregate-only)     AGGREGATE_ONLY=1; shift ;;
        --skip-plots)         SKIP_PLOTS=1; shift ;;
        -h|--help)            print_usage; exit 0 ;;
        -*)                   echo "Unknown option: $1" >&2; print_usage >&2; exit 1 ;;
        *)                    if [ -z "${TARGET}" ]; then TARGET="$1"; else echo "Only one folder argument is allowed." >&2; exit 1; fi; shift ;;
    esac
done

if [ -z "${TARGET}" ]; then
    echo "Missing folder argument (e.g. 'all' or 'runs/protocol/dim2')." >&2
    print_usage >&2
    exit 1
fi
if [ ! -f "src/train_parallel.py" ] || [ ! -d "src" ]; then
    echo "Run this script from the project root (the folder containing src/train_parallel.py)." >&2
    exit 1
fi

if [ "${TARGET}" = "all" ]; then
    TARGET="runs"
fi
TARGET="${TARGET%/}"
if [ ! -e "${TARGET}" ]; then
    echo "Folder not found: ${TARGET}" >&2
    exit 1
fi

if [ "${AGGREGATE_ONLY}" = 1 ]; then
    if [ -d "${TARGET}/dim2" ]; then TARGET="${TARGET}/dim2"; fi
    case "${TARGET}" in
        */dim[0-9]*/cbf*/seed*) TARGET="$(dirname "$(dirname "${TARGET}")")" ;;
        */dim[0-9]*/cbf*) TARGET="$(dirname "${TARGET}")" ;;
    esac
    exec "${PYTHON}" -m src.analyze_results --dimension_dir "${TARGET}" \
        --expected-seeds 10 --methods "${methods[@]}"
fi

steps_ok=0
steps_failed=0
failed_steps=""

# run_step "<description>" command args...   runs a command, records success / failure, keeps going
run_step() {
    description="$1"
    shift
    echo "--> ${description}"
    if "$@"; then
        steps_ok=$((steps_ok + 1))
    else
        steps_failed=$((steps_failed + 1))
        failed_steps="${failed_steps}
  - ${description}"
        echo "WARNING: step failed: ${description}" >&2
    fi
}

# mirrored_results_dir <runs folder> -> prints the matching results folder
mirrored_results_dir() {
    "${PYTHON}" -m src.paths mirror "$1"
}

checkpoints="$("${PYTHON}" -m src.paths checkpoints "${TARGET}")"
if [ -z "${checkpoints}" ]; then
    echo "No model.pt found below ${TARGET}. Did the training jobs finish?" >&2
    exit 1
fi
num_checkpoints="$(printf '%s\n' "${checkpoints}" | wc -l | tr -d ' ')"
echo "Found ${num_checkpoints} trained model(s) below ${TARGET}."

# ------------------------------------------------------------------ per-run evaluation + visualization
while IFS= read -r checkpoint; do
    [ -z "${checkpoint}" ] && continue
    run_dir="$(dirname "${checkpoint}")"
    run_results_dir="$(mirrored_results_dir "${run_dir}")"
    echo ""
    echo "=== ${run_dir}  ->  ${run_results_dir}"

    if [ "${SKIP_EVAL}" = 0 ]; then
        reuse_flag="--reuse_csv"
        if [ "${FORCE_EVAL}" = 1 ]; then reuse_flag=""; fi
        run_step "evaluation of ${run_dir}" "${PYTHON}" -m src.evaluate \
            --checkpoint "${checkpoint}" --episodes "${EPISODES}" \
            --output_csv "${run_dir}/final_evaluation.csv" ${reuse_flag} \
            --results_dir "${run_results_dir}"
    fi

    if [ "${SKIP_VISUALIZATION}" = 0 ]; then
        # shellcheck disable=SC2086  (CATEGORIES is intentionally split into separate arguments)
        run_step "trajectory visualization of ${run_dir}" "${PYTHON}" -m src.visualization.visualize_policy \
            --checkpoint "${checkpoint}" --categories ${CATEGORIES} --seed "${SEED}" \
            --results_dir "${run_results_dir}"
    fi
done <<EOF
${checkpoints}
EOF

# ------------------------------------------------------------------ per-dimension comparison plots / protocol report
if [ "${SKIP_PLOTS}" = 0 ]; then
    dimension_dirs="$("${PYTHON}" -m src.paths dim-dirs "${TARGET}")"
    if [ -z "${dimension_dirs}" ]; then
        echo ""
        echo "No dim<N> folder at or below ${TARGET}: skipping comparison plots (they need a whole dim<N> folder)."
    fi
    tab="$(printf '\t')"
    while IFS="${tab}" read -r parent_dir space_dim dimension_dir; do
        [ -z "${dimension_dir}" ] && continue
        dimension_results_dir="$(mirrored_results_dir "${dimension_dir}")"
        echo ""
        echo "=== ${dimension_dir}  ->  ${dimension_results_dir}"
        if compgen -G "${dimension_dir}/*/seed*/curriculum.csv" >/dev/null ||
           { [ -d "${dimension_dir}/cbf_fixed" ] && [ -d "${dimension_dir}/cbf_adaptive" ]; }; then
            run_step "paired staged analysis for ${dimension_dir}" "${PYTHON}" -m src.analyze_results \
                --dimension_dir "${dimension_dir}" --output_dir "${dimension_results_dir}" --methods "${methods[@]}"
        elif [ "$(basename "${parent_dir}")" = "protocol" ]; then
            run_step "protocol report for ${dimension_dir}" "${PYTHON}" -m src.legacy.run_protocol --mode report \
                --space_dim "${space_dim}" --runs_dir "${parent_dir}" \
                --results_dir "${dimension_results_dir}" --final_episodes "${EPISODES}"
        else
            if [ -d "${dimension_dir}/cbf_learnability" ]; then
                run_step "continuous sweep" "${PYTHON}" -m src.diagnostics.sweep "${dimension_dir}"
            fi
            run_step "comparison plots for ${dimension_dir}" "${PYTHON}" -m src.plotting \
                --runs_dir "${parent_dir}" --space_dim "${space_dim}" \
                --results_dir "${dimension_results_dir}" --final_episodes "${EPISODES}"
        fi
    done <<EOF
${dimension_dirs}
EOF
fi

echo ""
echo "Finished: ${steps_ok} step(s) succeeded, ${steps_failed} failed."
if [ "${steps_failed}" -gt 0 ]; then
    echo "Failed steps:${failed_steps}" >&2
    exit 1
fi
