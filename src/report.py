"""Markdown report for the experiments (same style as the protocol report of run_protocol.py).

    python -m src.plotting --runs_dir runs/experiments --space_dim 2     # also writes the report
    -> results/experiments/dim2/experiments_report.md

Compares the methods found under runs/experiments/dim<D>/ (by default CBF-RL and
CBF-RL + adaptive curriculum). The FIRST method is the reference; the others are reported with their
difference to it and a Welch t-test p-value over seeds. No conclusions are drawn automatically.
"""
import os

import numpy as np

from src.config import ALL_CATEGORIES, HELD_OUT_CATEGORIES, TRAIN_CATEGORIES
from src.plotting import mean_of, method_label, metric_values, std_of

REPORT_METRICS = (("safe_success", "safe success"), ("goal_rate", "goal rate"),
                  ("collision_rate", "collision"), ("timeout_rate", "timeout"),
                  ("violation_rate", "CBF viol. rate"), ("path_efficiency", "path eff."))
DIFFERENCE_METRICS = (("safe_success", "safe success"), ("collision_rate", "collision"),
                      ("timeout_rate", "timeout"), ("violation_rate", "CBF viol. rate"),
                      ("violation_rate_near", "CBF viol. rate near obstacles"))


# ====================================================================== formatting helpers
def format_mean_std(values, digits=2):
    """Format per-seed values as "mean ± std" (just "mean" for a single seed).

    Args:
        values: np.ndarray. Per-seed values.
        digits: int. Decimal places.

    Returns:
        str. "--" if no valid value exists.
    """
    mean_value = mean_of(values)
    if np.isnan(mean_value):
        return "--"
    if np.sum(~np.isnan(values)) <= 1:
        return f"{mean_value:.{digits}f}"
    return f"{mean_value:.{digits}f} ± {std_of(values):.{digits}f}"


def format_delta(first_values, second_values):
    """Difference of the means of two per-seed arrays, written with a sign.

    Args:
        first_values: np.ndarray. Per-seed values of the reference.
        second_values: np.ndarray. Per-seed values of the compared item.

    Returns:
        str. "second - first" such as "+0.12" or "-0.30"; "--" if either mean is undefined.
    """
    difference = mean_of(second_values) - mean_of(first_values)
    return "--" if np.isnan(difference) else f"{difference:+.2f}"


def format_p_value(first_values, second_values):
    """Welch t-test p-value between two per-seed arrays.

    Args:
        first_values: np.ndarray. Per-seed values of the reference.
        second_values: np.ndarray. Per-seed values of the compared item.

    Returns:
        str. "p=0.123", or "--" if SciPy is missing, a group has fewer than 2 seeds or both groups
        are constant.
    """
    try:
        from scipy import stats
    except ImportError:
        return "--"
    first_values, second_values = first_values[~np.isnan(first_values)], second_values[~np.isnan(second_values)]
    if len(first_values) < 2 or len(second_values) < 2:
        return "--"
    if np.std(first_values) == 0 and np.std(second_values) == 0:
        return "--"
    return f"p={stats.ttest_ind(second_values, first_values, equal_var=False).pvalue:.3f}"


def markdown_table(header, body_rows):
    """Render a Markdown table.

    Args:
        header: list[str]. Column titles.
        body_rows: list[list[str]]. One list of cell strings per table row.

    Returns:
        list[str]. The table as lines of text.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body_rows]
    return lines


def category_average(per_seed_rows, category_names, filter_state, metric_name):
    """Per-seed average of one metric over a group of categories.

    Args:
        per_seed_rows: list (one entry per seed) of row lists from read_final_evaluation_csv.
        category_names: list[str]. Categories to average.
        filter_state: str. "off" or "on".
        metric_name: str. Column of final_evaluation.csv.

    Returns:
        np.ndarray, shape (num_seeds,). NaN-aware mean over the categories of each seed.
    """
    stacked = np.stack([metric_values(per_seed_rows, name, filter_state, metric_name) for name in category_names])
    return np.nanmean(stacked, axis=0)


def read_training_settings(runs_dir, space_dim, method_name, run_list):
    """Read training steps, safety mode and curriculum from the metadata stored in model.pt.

    Args:
        runs_dir: str. Folder containing dim2/, dim3/.
        space_dim: int. 2 or 3.
        method_name: str. Method directory name.
        run_list: list of run dicts from discover_runs (the first seed is used).

    Returns:
        dict with the keys of the stored metadata (empty if model.pt or PyTorch is unavailable).
    """
    checkpoint_path = os.path.join(runs_dir, f"dim{space_dim}", method_name, run_list[0]["seed"], "model.pt")
    if not os.path.exists(checkpoint_path):
        return {}
    try:
        import torch
        return torch.load(checkpoint_path, weights_only=False).get("metadata", {})
    except Exception:  # unreadable checkpoint: the report just omits the settings
        return {}


# ====================================================================== report
def build_experiments_report(runs_by_method, runs_dir, space_dim, final_episodes=200):
    """Write the experiments report as Markdown lines.

    Args:
        runs_by_method: output of plotting.discover_runs. Runs without final_evaluation.csv are ignored.
            The first method is the reference of all differences.
        runs_dir: str. Folder containing dim2/, dim3/ (used to read the training metadata).
        space_dim: int. 2 or 3.
        final_episodes: int. Episodes per category of the final evaluation (text only; the CSV does not store it).

    Returns:
        list[str]. Lines of the report ([] if no method has a final evaluation).
    """
    results = {name: [run["final_rows"] for run in run_list if run["final_rows"]]
               for name, run_list in runs_by_method.items()}
    results = {name: per_seed_rows for name, per_seed_rows in results.items() if per_seed_rows}
    if not results:
        return []
    method_names = list(results)
    reference_name = method_names[0]
    all_names = [category.name for category in ALL_CATEGORIES]
    trained_names = [category.name for category in TRAIN_CATEGORIES]
    heldout_names = [category.name for category in HELD_OUT_CATEGORIES]
    settings = {name: read_training_settings(runs_dir, space_dim, name, runs_by_method[name]) for name in method_names}
    steps_text = ", ".join(f"{method_label(name)}: {settings[name].get('total_steps', '?'):,}"
                           if isinstance(settings[name].get("total_steps"), int)
                           else f"{method_label(name)}: ?" for name in method_names)
    safety_mode = settings[reference_name].get("safety", "?")

    lines = [f"# Experiment results ({space_dim}D, safety={safety_mode})", "",
             "- Methods: " + ", ".join(f"{method_label(name)} (`{name}`)" for name in method_names)
             + f"; reference for all differences: {method_label(reference_name)}",
             f"- Training steps per run: {steps_text}",
             f"- Final evaluation: {final_episodes} episodes per category on fixed seeded layouts",
             "- Seeds finished: " + ", ".join(f"{name}={len(rows)}" for name, rows in results.items()),
             "- Values are mean ± std over seeds. 'off' = raw policy action executed (what the policy itself "
             "has learned); 'on' = CBF filter executed too. Δ = method - reference; p = Welch t-test over seeds.",
             ""]

    # ---- overall
    lines += ["## 1. Overall - average over categories", ""]
    for group_title, group_names in (("trained-on categories", trained_names), ("held-out categories", heldout_names)):
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state}, {group_title} ({', '.join(group_names)}):", ""]
            body = [[method_label(name)] + [format_mean_std(category_average(results[name], group_names, filter_state, metric))
                                            for metric, _title in REPORT_METRICS] for name in method_names]
            lines += markdown_table(["method"] + [title for _metric, title in REPORT_METRICS], body)
            lines.append("")

    # ---- differences with p-values
    if len(method_names) > 1:
        lines += ["## 2. Difference to the reference (per-seed averages over the category group)", ""]
        for group_title, group_names in (("trained-on categories", trained_names), ("held-out categories", heldout_names)):
            for filter_state in ("off", "on"):
                lines += [f"Filter {filter_state}, {group_title}:", ""]
                body = []
                for name in method_names[1:]:
                    for metric, title in DIFFERENCE_METRICS:
                        reference_values = category_average(results[reference_name], group_names, filter_state, metric)
                        method_values = category_average(results[name], group_names, filter_state, metric)
                        body.append([method_label(name), title, format_mean_std(reference_values),
                                     format_mean_std(method_values), format_delta(reference_values, method_values),
                                     format_p_value(reference_values, method_values)])
                lines += markdown_table(["method", "metric", method_label(reference_name), "method", "Δ", "p"], body)
                lines.append("")

    # ---- per category
    lines += ["## 3. Per category", ""]
    for metric, title in (("safe_success", "safe success"), ("collision_rate", "collision rate")):
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state} ({title}):", ""]
            body = []
            for category_name in all_names:
                reference_values = metric_values(results[reference_name], category_name, filter_state, metric)
                row = [category_name + (" (held-out)" if category_name in heldout_names else ""),
                       format_mean_std(reference_values)]
                for name in method_names[1:]:
                    method_values = metric_values(results[name], category_name, filter_state, metric)
                    row += [format_mean_std(method_values), format_delta(reference_values, method_values),
                            format_p_value(reference_values, method_values)]
                body.append(row)
            header = ["category", method_label(reference_name)]
            for name in method_names[1:]:
                header += [method_label(name), "Δ", "p"]
            lines += markdown_table(header, body)
            lines.append("")

    # ---- full metrics
    lines += ["## 4. Full metrics per method", ""]
    for name in method_names:
        for filter_state in ("off", "on"):
            lines += [f"{method_label(name)}, filter {filter_state}:", ""]
            body = [[category_name] + [format_mean_std(metric_values(results[name], category_name, filter_state, metric))
                                       for metric, _title in REPORT_METRICS] for category_name in all_names]
            lines += markdown_table(["category"] + [title for _metric, title in REPORT_METRICS], body)
            lines.append("")

    lines += ["## Notes", "",
              "- Differences smaller than the seed-to-seed std are not reliable. With few seeds the p-values have "
              "little power, and many comparisons are shown, so single small p-values are expected by chance.",
              "- The pooled CBF violation rate depends on the outcome mix and is not comparable between filter off "
              "and on (see CHANGES.md section 4); 'near obstacles' normalizes for exposure.",
              "- In the learning-curve figures 'seen' means categories trained on and 'heldout' means categories "
              "never trained on; learning_curve_training.png shows the trained-on ones only.",
              "- Collision rate with the filter on is close to zero by construction; the filter-on failures are "
              "mostly timeouts.",
              "- Training rewards (rewards.png) are collected on each method's own category mix: an adaptive "
              "curriculum trains more on harder categories, so a lower training reward is expected and does not "
              "mean a worse policy. Compare methods on the fixed-layout final evaluation instead."]
    return lines


def write_experiments_report(runs_by_method, runs_dir, space_dim, results_dir, final_episodes=200):
    """Write experiments_report.md into the results folder.

    Args:
        runs_by_method: output of plotting.discover_runs.
        runs_dir: str. Folder containing dim2/, dim3/.
        space_dim: int. 2 or 3.
        results_dir: str. Output folder (created if needed).
        final_episodes: int. Episodes per category of the final evaluation (text only).

    Returns:
        str or None. Path of the report, or None if no run has a final_evaluation.csv.
    """
    lines = build_experiments_report(runs_by_method, runs_dir, space_dim, final_episodes)
    if not lines:
        print("No final_evaluation.csv found; skipping experiments_report.md.")
        return None
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "experiments_report.md")
    with open(report_path, "w") as report_file:
        report_file.write("\n".join(lines) + "\n")
    return report_path
