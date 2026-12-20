"""Sample-efficiency comparison of finished runs: steps to reach a success level, learning-curve AUC, final success.

Curricula often change HOW FAST a policy learns more than where it ends up, so final success alone can hide a benefit.
For every method this script reads <runs_dir>/<method>/seed*/metrics.csv (written by train.py / train_parallel.py) and
reports, as mean +- std over seeds:
  * auc            average of the evaluation success over the whole training (area under the learning curve / steps)
  * steps_to_level environment steps until the (3-point smoothed) success first reaches `--level` (NaN-aware:
                   `reached` gives the fraction of seeds that got there at all)
  * final          mean success of the last 3 evaluations
and a Welch t-test of every method against the reference method (the first one in --methods or the alphabetically
first). With few seeds the minimum detectable effect is printed too.

Usage:
    python -m src.diagnostics.sample_efficiency_report --runs_dir runs/experiments/dim2 --methods cbf cbf_adaptive --level 0.5 \
        --output results/sample_efficiency_dim2.md
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats


def parse_arguments():
    """Parse command-line options.

    Args:
        None (reads sys.argv).

    Returns:
        argparse.Namespace with runs_dir, methods, column, level, output.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs_dir", required=True, help="folder containing <method>/seed*/metrics.csv")
    parser.add_argument("--methods", nargs="*", default=None,
                        help="methods to compare, reference first (default: every folder found, alphabetical)")
    parser.add_argument("--column", default="seen_safe_success",
                        help="metrics.csv column used as success (e.g. seen_safe_success, heldout_safe_success)")
    parser.add_argument("--level", type=float, default=0.5, help="success level for steps_to_level")
    parser.add_argument("--output", default=None, help="markdown file to write (default: print only)")
    return parser.parse_args()


def summarize_curve(metrics, column, level):
    """Reduce one learning curve to AUC, steps-to-level and final success.

    Args:
        metrics: pd.DataFrame. Content of one metrics.csv (needs the columns `step` and `column`).
        column: str. Success column to analyse.
        level: float. Success level whose first crossing is reported.

    Returns:
        dict with
            auc: float. Trapezoid integral of the smoothed curve divided by the step range (0..1).
            steps_to_level: float. First step with smoothed success >= level (NaN if never reached).
            final: float. Mean of the last 3 evaluations.
    """
    steps = metrics["step"].to_numpy(dtype=float)
    smoothed_success = metrics[column].rolling(3, min_periods=1).mean().to_numpy()
    reached_positions = np.flatnonzero(smoothed_success >= level)
    return {"auc": float(np.trapezoid(smoothed_success, steps) / (steps[-1] - steps[0])),
            "steps_to_level": float(steps[reached_positions[0]]) if len(reached_positions) else float("nan"),
            "final": float(metrics[column].tail(3).mean())}


def collect_method_summaries(runs_dir, methods, column, level):
    """Summarize the learning curve of every seed of every method.

    Args:
        runs_dir: str. Folder with <method>/seed*/metrics.csv.
        methods: list[str]. Method folder names.
        column: str. Success column to analyse.
        level: float. Success level for steps_to_level.

    Returns:
        pd.DataFrame with one row per (method, seed) and the columns of summarize_curve.
    """
    rows = []
    for method in methods:
        for metrics_path in sorted(glob.glob(os.path.join(runs_dir, method, "seed*", "metrics.csv"))):
            summary = summarize_curve(pd.read_csv(metrics_path), column, level)
            rows.append({"method": method, "seed": os.path.basename(os.path.dirname(metrics_path)), **summary})
    return pd.DataFrame(rows)


def build_report(summaries, methods, column, level):
    """Create the markdown report from per-seed summaries.

    Args:
        summaries: pd.DataFrame from collect_method_summaries.
        methods: list[str]. Methods in display order; methods[0] is the reference of the tests.
        column: str. Success column that was analysed (for the title).
        level: float. Success level used for steps_to_level.

    Returns:
        str. Markdown report (table plus Welch p-values and the minimum detectable effect).
    """
    lines = [f"# Sample efficiency ({column}, level {level})", "",
             "| method | seeds | AUC | steps to level (reached) | final | p(AUC) vs ref | p(final) vs ref |",
             "|---|---|---|---|---|---|---|"]
    reference = summaries[summaries["method"] == methods[0]]
    for method in methods:
        subset = summaries[summaries["method"] == method]
        if subset.empty:
            continue
        steps_values = subset["steps_to_level"].dropna()
        steps_text = (f"{steps_values.mean():,.0f} ± {steps_values.std(ddof=1) if len(steps_values) > 1 else float('nan'):,.0f}"
                      f" ({len(steps_values)}/{len(subset)})")
        if method == methods[0] or len(subset) < 2 or len(reference) < 2:
            p_auc = p_final = float("nan")
        else:
            p_auc = stats.ttest_ind(reference["auc"], subset["auc"], equal_var=False)[1]
            p_final = stats.ttest_ind(reference["final"], subset["final"], equal_var=False)[1]
        lines.append(f"| {method} | {len(subset)} | {subset['auc'].mean():.3f} ± {subset['auc'].std(ddof=1):.3f} | "
                     f"{steps_text} | {subset['final'].mean():.3f} ± {subset['final'].std(ddof=1):.3f} | "
                     f"{p_auc:.2f} | {p_final:.2f} |")
    pooled_std = float(np.sqrt(summaries.groupby("method")["final"].var(ddof=1).mean()))
    seeds = int(summaries.groupby("method").size().min())
    lines += ["", f"With {seeds} seeds per method the smallest detectable difference in final success "
                  f"(80 % power, alpha 0.05) is about {2.8 * pooled_std * np.sqrt(2 / seeds):.3f}."]
    return "\n".join(lines)


def main():
    """Entry point: collect summaries, print and optionally save the report.

    Args:
        None (options from parse_arguments()).

    Returns:
        None.
    """
    arguments = parse_arguments()
    methods = arguments.methods or sorted(
        name for name in os.listdir(arguments.runs_dir)
        if glob.glob(os.path.join(arguments.runs_dir, name, "seed*", "metrics.csv")))
    summaries = collect_method_summaries(arguments.runs_dir, methods, arguments.column, arguments.level)
    report = build_report(summaries, methods, arguments.column, arguments.level)
    print(report)
    if arguments.output:
        os.makedirs(os.path.dirname(arguments.output) or ".", exist_ok=True)
        with open(arguments.output, "w") as report_file:
            report_file.write(report)


if __name__ == "__main__":
    main()
