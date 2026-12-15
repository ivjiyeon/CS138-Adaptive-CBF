"""Plots over trained runs: multi-run comparison figures, per-run evaluation report, protocol figure.

Used by evaluate.py (per-run report), run_protocol.py (protocol figure) and as a command line tool:

    python -m src.plotting --runs_dir runs/experiments --space_dim 2
    # reads   runs/experiments/dim2/<method>/seed*/{metrics.csv,train_losses.csv,final_evaluation.csv}
    # writes  results/experiments/dim2/   (mirrors the runs folder, see src/paths.py)

Files written for a dim<D> results folder:
    learning_curves.png           safe success / collision / violation rate vs. training steps
    heldout_generalization.png    final performance on each never-trained-on category
    curriculum_behavior.png       sampling probabilities and per-category violation rate over time
    filter_gap.png                policy with CBF filter on vs. off
    safety_vs_efficiency.png      safe success vs. path efficiency / goal rate
    training_losses.png           PPO policy / value loss, entropy, KL, clip fraction, rewards
    evaluation_losses.png         critic loss, episode return and CBF penalty
    summary.csv                   final mean and 95% bootstrap CI over seeds per method / split / filter
    comparison_report.md          headline tables (filter off and on side by side) and paired
                                  differences of the adaptive curriculum vs. every baseline (src/report.py)

Per-run evaluation report (plot_evaluation / write_latex_table) and the protocol comparison
(plot_protocol_comparison) are written by evaluate.py and run_protocol.py.
"""
import argparse
import csv
import glob
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # no display needed (e.g. on a cluster login node)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from src.config import ALL_CATEGORIES, HELD_OUT_CATEGORIES
from src.paths import results_directory_for
from src.stats import bootstrap_mean_ci

METHOD_ORDER = ["rl", "cbf", "cbf_fixed", "cbf_mix_static", "cbf_mix_replay", "cbf_adaptive",
                "cbf_adaptive_pref", "sparse_only", "curriculum"]
METHOD_LABELS = {
    "rl": "Standard RL",
    "cbf": "CBF-RL (uniform sampling)",
    "cbf_fixed": "CBF-RL + fixed curriculum",
    "cbf_mix_static": "CBF-RL + adaptive's overall mix (static)",
    "cbf_mix_replay": "CBF-RL + adaptive's schedule (replayed)",
    "cbf_adaptive": "CBF-RL + adaptive curriculum",
    "cbf_adaptive_pref": "CBF-RL + adaptive curriculum + adaptive safety",
    "sparse_only": "Trained on sparse only",
    "curriculum": "Trained with adaptive curriculum",
}
SUMMARY_METRICS = ("safe_success", "collision_rate", "timeout_rate", "goal_rate",
                   "violation_rate", "violation_magnitude", "path_efficiency", "spl")
FINAL_EVALUATION_METRICS = ("violation_rate", "violation_magnitude", "intervention_magnitude",
                            "collision_rate", "timeout_rate", "goal_rate", "safe_success",
                            "path_efficiency", "spl")
CURVE_RESAMPLES = 2000   # bootstrap resamples per point of a learning curve (keeps plotting fast)


# ====================================================================== data loading
def read_metrics_csv(path):
    """Read a numeric CSV (such as metrics.csv written by train.py) into column arrays.

    Args:
        path: str. CSV file with a header row; empty cells are read as NaN.

    Returns:
        dict mapping column name -> np.ndarray of floats (one entry per CSV row).
    """
    with open(path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)
        column_names = reader.fieldnames
    return {column_name: np.array([float(row[column_name]) if row[column_name] != "" else np.nan
                                   for row in rows])
            for column_name in column_names}


def read_final_evaluation_csv(path):
    """Read final_evaluation.csv written by evaluate.py --output_csv.

    Args:
        path: str. CSV with columns category, split, filter and the evaluation metrics.

    Returns:
        list of dicts, one per (category, filter) row; metric values are floats, the
        columns category / split / filter stay strings.
    """
    with open(path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    for row in rows:
        for column_name in row:
            if column_name not in ("category", "split", "filter"):
                row[column_name] = float(row[column_name])
    return rows


def discover_runs(runs_dir, space_dim, method_names=None):
    """Find all finished runs for one space dimension.

    Args:
        runs_dir: str. Root folder that contains dim2/, dim3/, ...
        space_dim: int. 2 or 3.
        method_names: optional iterable of method directory names to include.

    Returns:
        dict mapping method name -> list of run dicts with keys
            "seed" (str), "metrics" (dict of column arrays from metrics.csv) and
            "train_losses" (dict of column arrays from train_losses.csv, or None if missing) and
            "final_rows" (list from final_evaluation.csv, or None if that file is missing).
        Methods are ordered like METHOD_ORDER; unknown methods come last.
    """
    if method_names is None:
        method_directories = sorted(glob.glob(os.path.join(runs_dir, f"dim{space_dim}", "*")))
    else:
        method_directories = [
            os.path.join(runs_dir, f"dim{space_dim}", method_name)
            for method_name in method_names
            if os.path.isdir(os.path.join(runs_dir, f"dim{space_dim}", method_name))
        ]
    runs_by_method = {}
    for method_directory in method_directories:
        method_name = os.path.basename(method_directory)
        run_list = []
        for seed_directory in sorted(glob.glob(os.path.join(method_directory, "seed*"))):
            metrics_path = os.path.join(seed_directory, "metrics.csv")
            if not os.path.exists(metrics_path):
                continue
            final_path = os.path.join(seed_directory, "final_evaluation.csv")
            losses_path = os.path.join(seed_directory, "train_losses.csv")
            run_list.append({
                "seed": os.path.basename(seed_directory),
                "metrics": read_metrics_csv(metrics_path),
                "train_losses": read_metrics_csv(losses_path) if os.path.exists(losses_path) else None,
                "final_rows": read_final_evaluation_csv(final_path) if os.path.exists(final_path) else None,
            })
        if run_list:
            runs_by_method[method_name] = run_list

    def sort_key(method_name):
        """Args:
            method_name: str. Method identifier.

        Returns:
            int. Position in METHOD_ORDER (unknown methods sort last).
        """
        return METHOD_ORDER.index(method_name) if method_name in METHOD_ORDER else len(METHOD_ORDER)

    return {method_name: runs_by_method[method_name] for method_name in sorted(runs_by_method, key=sort_key)}


# ====================================================================== helpers
def method_color(method_name):
    """Args:
        method_name: str. Method identifier (e.g. "cbf_adaptive").

    Returns:
        RGBA tuple. A stable color so the same method looks identical in every figure.
    """
    fixed_colors = {"sparse_only": "tab:orange", "curriculum": "tab:blue"}  # same as the protocol bars
    if method_name in fixed_colors:
        return matplotlib.colors.to_rgba(fixed_colors[method_name])
    colormap = plt.get_cmap("tab10")
    index = METHOD_ORDER.index(method_name) if method_name in METHOD_ORDER else len(METHOD_ORDER)
    return colormap(index % 10)


def method_label(method_name):
    """Args:
        method_name: str. Method identifier.

    Returns:
        str. Human-readable legend label (falls back to the identifier).
    """
    return METHOD_LABELS.get(method_name, method_name)


def ci_band(values, num_resamples=CURVE_RESAMPLES):
    """Mean and 95% bootstrap interval over seeds for every column of a (seeds, points) array.

    Args:
        values: np.ndarray, shape (num_seeds, num_points).
        num_resamples: int. Bootstrap resamples.

    Returns:
        (mean, low, high), each np.ndarray of shape (num_points,).
    """
    return bootstrap_mean_ci(values, num_resamples=num_resamples)


def ci_error_bar(values):
    """Mean and asymmetric error-bar lengths of the 95% bootstrap interval (for axis.bar yerr).

    Args:
        values: array-like of per-seed values.

    Returns:
        (mean, [lower_length, upper_length]); zeros for undefined or single-seed values.
    """
    mean_value, low, high = bootstrap_mean_ci(values)
    if np.isnan(mean_value):
        return float("nan"), [0.0, 0.0]
    return mean_value, [mean_value - low, high - mean_value]


def has_column(run_list, column_name):
    """Args:
        run_list: list of run dicts from discover_runs.
        column_name: str. metrics.csv column.

    Returns:
        bool. True if every run logged that column (older runs may lack new metrics).
    """
    return all(column_name in run["metrics"] for run in run_list)


def stack_over_seeds(run_list, column_name):
    """Stack one metrics.csv column across seeds (truncated to the shortest run).

    Args:
        run_list: list of run dicts from discover_runs for one method.
        column_name: str. Column of metrics.csv, e.g. "seen_safe_success".

    Returns:
        training_steps: np.ndarray, shape (num_evals,). Environment steps of each evaluation.
        values: np.ndarray, shape (num_seeds, num_evals). The column for every seed.
    """
    shortest_length = min(len(run["metrics"]["step"]) for run in run_list)
    training_steps = run_list[0]["metrics"]["step"][:shortest_length]
    values = np.stack([run["metrics"][column_name][:shortest_length] for run in run_list])
    return training_steps, values


def format_steps_axis(axis):
    """Show training-step ticks compactly (e.g. 200k, 1M) so labels never overlap.

    Args:
        axis: matplotlib Axes whose x axis holds environment steps.

    Returns:
        None. Modifies the axis in place.
    """
    def compact_label(step_value, _tick_position):
        """Args:
            step_value: float. Tick value in environment steps.
            _tick_position: int. Tick index (unused, required by FuncFormatter).

        Returns:
            str. Label such as "200k" or "1.0M".
        """
        if step_value >= 1_000_000:
            return f"{step_value / 1_000_000:.1f}M"
        return f"{step_value / 1000:.0f}k"

    axis.xaxis.set_major_formatter(FuncFormatter(compact_label))


def save_figure(figure, results_dir, file_name):
    """Save a figure as PNG in the results folder and close it.

    Args:
        figure: matplotlib Figure.
        results_dir: str. Output folder (created if needed).
        file_name: str. File name such as "learning_curves.png".

    Returns:
        str. Full path of the saved image.
    """
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, file_name)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def final_group_mean(final_rows, split, filter_state, metric_name):
    """Average one final-evaluation metric over the categories of a split.

    Args:
        final_rows: list of row dicts from read_final_evaluation_csv.
        split: str. "seen" or "heldout".
        filter_state: str. "on" or "off" (was the CBF filter executed during evaluation).
        metric_name: str. One of FINAL_EVALUATION_METRICS.

    Returns:
        float. NaN-ignoring mean over matching rows (NaN if there are none).
    """
    matching_values = [row[metric_name] for row in final_rows
                       if row["split"] == split and row["filter"] == filter_state]
    return float(np.nanmean(matching_values)) if matching_values else float("nan")


# ====================================================================== plot 1
def plot_learning_curves(runs_by_method, space_dim, results_dir):
    """Learning curves: safe success, collision rate and CBF violation rate vs. training steps.

    Top row = training categories (seen), bottom row = held-out categories. Lines are the
    mean over seeds, shaded bands are 95% bootstrap intervals of that mean. All values come
    from the UNFILTERED policy evaluated during training.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Only used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure.
    """
    metric_panels = [("safe_success", "Safe success rate"),
                     ("collision_rate", "Collision rate"),
                     ("timeout_rate", "Timeout rate"),
                     ("violation_rate", "CBF violation rate")]
    split_rows = [("seen", "seen (training) categories"), ("heldout", "held-out categories")]
    figure, axes = plt.subplots(len(split_rows), len(metric_panels), figsize=(20, 8), sharex=True)

    for row_index, (split_prefix, split_title) in enumerate(split_rows):
        for column_index, (metric_name, metric_title) in enumerate(metric_panels):
            axis = axes[row_index, column_index]
            for method_name, run_list in runs_by_method.items():
                if not has_column(run_list, f"{split_prefix}_{metric_name}"):
                    continue
                training_steps, values = stack_over_seeds(run_list, f"{split_prefix}_{metric_name}")
                mean_values, low_values, high_values = ci_band(values)
                axis.plot(training_steps, mean_values, color=method_color(method_name),
                          label=method_label(method_name), linewidth=2)
                axis.fill_between(training_steps, low_values, high_values,
                                  color=method_color(method_name), alpha=0.2)
            axis.set_title(f"{metric_title} - {split_title}", fontsize=10)
            axis.set_ylim(-0.02, 1.02)
            axis.grid(alpha=0.3)
            format_steps_axis(axis)
            if row_index == len(split_rows) - 1:
                axis.set_xlabel("training environment steps")
    axes[0, 0].legend(fontsize=8, loc="best")
    figure.suptitle(f"Learning curves ({space_dim}D, unfiltered policy, mean and 95% bootstrap CI over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "learning_curves.png")


# ====================================================================== plot 2
def plot_heldout_generalization(runs_by_method, space_dim, results_dir):
    """Grouped bars: final safe success and violation rate on each held-out category.

    Uses the last evaluation row of metrics.csv (unfiltered policy). Error bars are 95%
    bootstrap intervals over seeds.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure.
    """
    category_names = [category.name for category in HELD_OUT_CATEGORIES]
    metric_panels = [("safe_success", "Safe success rate (higher is better)"),
                     ("violation_rate", "CBF violation rate (lower is better)")]
    figure, axes = plt.subplots(1, len(metric_panels), figsize=(14, 5))
    num_methods = len(runs_by_method)
    bar_width = 0.8 / num_methods

    for axis, (metric_name, metric_title) in zip(axes, metric_panels):
        for method_index, (method_name, run_list) in enumerate(runs_by_method.items()):
            means, error_lengths = [], []
            for category_name in category_names:
                final_values = [run["metrics"][f"{metric_name}_{category_name}"][-1] for run in run_list]
                mean_value, error_length = ci_error_bar(final_values)
                means.append(mean_value)
                error_lengths.append(error_length)
            positions = np.arange(len(category_names)) + (method_index - (num_methods - 1) / 2) * bar_width
            axis.bar(positions, means, bar_width, yerr=np.array(error_lengths).T, capsize=3,
                     color=method_color(method_name), label=method_label(method_name))
        axis.set_xticks(np.arange(len(category_names)))
        axis.set_xticklabels(category_names)
        axis.set_title(metric_title)
        axis.set_ylim(0, 1.05)
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    figure.suptitle(f"Generalization to held-out environments ({space_dim}D, final evaluation)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "heldout_generalization.png")


# ====================================================================== plot 3
def plot_curriculum_behavior(runs_by_method, space_dim, results_dir):
    """Show how the adaptive curriculum reacts to the policy's weaknesses.

    For every method whose name contains "adaptive" (one row each):
      left  - stacked area of the category sampling probabilities over training,
      right - heatmap of the unfiltered CBF violation rate per training category.
    Both are averaged over seeds. (Uniform and fixed curricula are skipped: their logged
    probabilities are not informative.)

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str or None. Path of the saved figure, or None if no adaptive run exists.
    """
    adaptive_methods = [name for name in runs_by_method
                        if ("adaptive" in name or "mix" in name) and name != "rl"]
    if not adaptive_methods:
        print("No adaptive-curriculum runs found; skipping curriculum behavior plot.")
        return None
    probability_prefix = "sampling_prob_"
    category_names = [column_name[len(probability_prefix):]
                      for column_name in runs_by_method[adaptive_methods[0]][0]["metrics"]
                      if column_name.startswith(probability_prefix)]
    figure, axes = plt.subplots(len(adaptive_methods), 2,
                                figsize=(14, 4.2 * len(adaptive_methods)), squeeze=False)

    for row_index, method_name in enumerate(adaptive_methods):
        run_list = runs_by_method[method_name]
        probability_axis, heatmap_axis = axes[row_index]

        probability_series = []
        violation_series = []
        for category_name in category_names:
            training_steps, probabilities = stack_over_seeds(run_list, f"sampling_prob_{category_name}")
            _steps, violations = stack_over_seeds(run_list, f"violation_rate_{category_name}")
            probability_series.append(probabilities.mean(axis=0))
            violation_series.append(violations.mean(axis=0))

        probability_axis.stackplot(training_steps, probability_series, labels=category_names, alpha=0.85)
        probability_axis.set_ylim(0, 1)
        probability_axis.set_ylabel("sampling probability")
        probability_axis.set_title(f"{method_label(method_name)}: curriculum sampling distribution", fontsize=9)
        probability_axis.legend(fontsize=8, loc="upper left", ncol=2)

        heatmap = heatmap_axis.imshow(np.array(violation_series), aspect="auto", origin="lower",
                                      extent=[training_steps[0], training_steps[-1],
                                              -0.5, len(category_names) - 0.5],
                                      cmap="magma_r")
        heatmap_axis.set_yticks(range(len(category_names)))
        heatmap_axis.set_yticklabels(category_names)
        heatmap_axis.set_title("CBF violation rate per category (unfiltered policy)")
        figure.colorbar(heatmap, ax=heatmap_axis, label="violation rate")
        for axis in (probability_axis, heatmap_axis):
            axis.set_xlabel("training environment steps")
            format_steps_axis(axis)

    figure.suptitle(f"Adaptive curriculum behavior ({space_dim}D, mean over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "curriculum_behavior.png")


# ====================================================================== plot 5
def plot_filter_gap(runs_by_method, space_dim, results_dir):
    """Compare the policy with the CBF filter executed (on) vs. raw policy actions (off).

    A small gap between the bars means the policy has internalized safe behavior and no
    longer relies on the runtime filter. Values come from final_evaluation.csv, averaged
    over the categories of each split and then over seeds (error bars: 95% bootstrap CI).

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str or None. Path of the saved figure, or None if no final_evaluation.csv was found.
    """
    methods_with_final = {name: [run for run in run_list if run["final_rows"]]
                          for name, run_list in runs_by_method.items()}
    methods_with_final = {name: run_list for name, run_list in methods_with_final.items() if run_list}
    if not methods_with_final:
        print("No final_evaluation.csv found; skipping filter-gap plot.")
        return None

    split_rows = [("seen", "seen categories"), ("heldout", "held-out categories")]
    metric_panels = [("safe_success", "Safe success rate"), ("collision_rate", "Collision rate"),
                     ("timeout_rate", "Timeout rate"), ("violation_rate", "CBF violation rate")]
    figure, axes = plt.subplots(len(split_rows), len(metric_panels), figsize=(24, 8), squeeze=False)
    method_names = list(methods_with_final)
    positions = np.arange(len(method_names))
    bar_width = 0.38

    for row_index, (split_name, split_title) in enumerate(split_rows):
        for column_index, (metric_name, metric_title) in enumerate(metric_panels):
            axis = axes[row_index, column_index]
            for filter_offset, filter_state, hatch in ((-bar_width / 2, "on", ""), (bar_width / 2, "off", "//")):
                means, error_lengths = [], []
                for method_name in method_names:
                    per_seed_values = [final_group_mean(run["final_rows"], split_name, filter_state, metric_name)
                                       if metric_name in run["final_rows"][0] else float("nan")
                                       for run in methods_with_final[method_name]]
                    mean_value, error_length = ci_error_bar(per_seed_values)
                    means.append(mean_value)
                    error_lengths.append(error_length)
                axis.bar(positions + filter_offset, means, bar_width, yerr=np.array(error_lengths).T,
                         capsize=3, hatch=hatch,
                         color=[method_color(name) for name in method_names],
                         edgecolor="black", linewidth=0.6)
            axis.set_xticks(positions)
            axis.set_xticklabels([method_label(name) for name in method_names],
                                 fontsize=7, rotation=35, ha="right")
            axis.set_title(f"{metric_title} - {split_title}")
            axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.3)

    # legend explains the hatch pattern (solid = filter on, hatched = filter off)
    solid_patch = plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="black")
    hatched_patch = plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="black", hatch="//")
    axes[0, 0].legend([solid_patch, hatched_patch], ["CBF filter ON", "CBF filter OFF (raw policy)"],
                      fontsize=8, loc="best")
    figure.suptitle(f"Does the policy rely on the safety filter? ({space_dim}D, mean and 95% bootstrap CI over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "filter_gap.png")


# ====================================================================== plot 6
def plot_safety_vs_efficiency(runs_by_method, space_dim, results_dir):
    """Scatter plots of the safety / task-performance trade-off (held-out categories).

    Left:  path efficiency vs. safe success rate (is safety bought with detours?).
    Right: goal rate vs. safe success rate (points far below the diagonal reach the goal
           but violate safety).
    One small marker per seed, one large marker per method mean. Uses the last evaluation
    of metrics.csv (unfiltered policy, averaged over held-out categories).

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure.
    """
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [("heldout_path_efficiency", "Path efficiency of successful episodes "
                                          "(min(1, (start-goal - goal radius) / travelled))"),
              ("heldout_goal_rate", "Goal success rate (any safety outcome)")]

    for axis, (horizontal_column, horizontal_title) in zip(axes, panels):
        for method_name, run_list in runs_by_method.items():
            if not has_column(run_list, horizontal_column):
                continue
            horizontal_values = np.array([run["metrics"][horizontal_column][-1] for run in run_list])
            safe_success_values = np.array([run["metrics"]["heldout_safe_success"][-1] for run in run_list])
            axis.scatter(horizontal_values, safe_success_values, color=method_color(method_name),
                         alpha=0.45, s=30)
            axis.scatter(np.nanmean(horizontal_values), safe_success_values.mean(),
                         color=method_color(method_name), s=150, edgecolor="black",
                         label=method_label(method_name), zorder=3)
        if horizontal_column == "heldout_goal_rate":
            axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        axis.set_xlabel(horizontal_title)
        axis.set_ylabel("Safe success rate (held-out)")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    figure.suptitle(f"Safety vs. task performance ({space_dim}D, held-out categories, "
                    f"small = seeds, large = mean)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "safety_vs_efficiency.png")


# ====================================================================== loss plots
def smooth_series(values, window):
    """Trailing moving average that keeps the length of the input.

    Args:
        values: np.ndarray, shape (num_points,). Raw series.
        window: int. Averaging window (1 = no smoothing).

    Returns:
        np.ndarray, shape (num_points,). Smoothed series (the start is padded with the first value).
    """
    if window <= 1 or len(values) < 2:
        return values
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def stack_training_losses(run_list, column_name, smoothing_window):
    """Stack one train_losses.csv column across seeds (smoothed, truncated to the shortest run).

    Args:
        run_list: list of run dicts from discover_runs for one method (all with train_losses).
        column_name: str. Column of train_losses.csv, e.g. "value_loss".
        smoothing_window: int. Moving-average window in PPO updates.

    Returns:
        training_steps: np.ndarray, shape (num_updates,). Environment steps of each update.
        values: np.ndarray, shape (num_seeds, num_updates). Smoothed column for every seed.
    """
    shortest_length = min(len(run["train_losses"]["step"]) for run in run_list)
    training_steps = run_list[0]["train_losses"]["step"][:shortest_length]
    values = np.stack([smooth_series(run["train_losses"][column_name][:shortest_length], smoothing_window)
                       for run in run_list])
    return training_steps, values


def plot_training_losses(runs_by_method, space_dim, results_dir, smoothing_window=5):
    """Training losses and diagnostics of PPO, one line per method (mean +- std over seeds).

    Panels: policy loss, value loss (log scale), entropy, policy std, approximate KL, clip
    fraction, and the mean per-step task reward and CBF reward collected in the rollouts.
    Values are averages over each PPO update's minibatches, smoothed with a moving average.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.
        smoothing_window: int. Moving-average window in PPO updates.

    Returns:
        str or None. Path of the saved figure, or None if no run has a train_losses.csv.
    """
    methods_with_losses = {name: [run for run in run_list if run["train_losses"]]
                           for name, run_list in runs_by_method.items()}
    methods_with_losses = {name: run_list for name, run_list in methods_with_losses.items() if run_list}
    if not methods_with_losses:
        print("No train_losses.csv found (runs made before loss logging); skipping training-loss plot.")
        return None

    panels = [("policy_loss", "Policy loss (clipped surrogate)", False),
              ("value_loss", "Value loss (critic MSE, log scale)", True),
              ("entropy", "Policy entropy", False),
              ("policy_std", "Policy standard deviation", False),
              ("approx_kl", "Approximate KL per update", False),
              ("clip_fraction", "PPO clip fraction", False),
              ("mean_task_reward", "Mean per-step task reward", False),
              ("mean_cbf_reward", "Mean per-step CBF reward (<= 0)", False),
              ("epochs_completed", "PPO epochs before KL early stop", False),
              ("filter_active_fraction", "Fraction of steps the filter acted", False),
              ("stall_fraction", "Fraction of stalled steps", False),
              ("timeout_fraction", "Training-episode timeout fraction", False)]
    figure, axes = plt.subplots(3, 4, figsize=(20, 12), sharex=True)
    for axis, (column_name, panel_title, use_log_scale) in zip(axes.ravel(), panels):
        for method_name, run_list in methods_with_losses.items():
            if not all(column_name in run["train_losses"] for run in run_list):
                continue
            training_steps, values = stack_training_losses(run_list, column_name, smoothing_window)
            mean_values = np.nanmean(values, axis=0)
            std_values = np.nanstd(values, axis=0)
            axis.plot(training_steps, mean_values, color=method_color(method_name),
                      label=method_label(method_name), linewidth=1.8)
            axis.fill_between(training_steps, mean_values - std_values, mean_values + std_values,
                              color=method_color(method_name), alpha=0.2)
        if use_log_scale:
            axis.set_yscale("log")
        axis.set_title(panel_title, fontsize=10)
        axis.grid(alpha=0.3)
        format_steps_axis(axis)
    for axis in axes[-1]:
        axis.set_xlabel("training environment steps")
    axes[0, 0].legend(fontsize=7, loc="best")
    figure.suptitle(f"Training losses ({space_dim}D, mean +- std over seeds, "
                    f"moving average over {smoothing_window} updates)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "training_losses.png")


def plot_evaluation_losses(runs_by_method, space_dim, results_dir):
    """Evaluation-time losses of the UNFILTERED policy during training.

    Columns: critic value loss (mean squared error between the critic's estimate and the discounted
    return actually obtained in evaluation episodes, log scale), mean evaluation episode return,
    and mean per-step CBF penalty (lower is safer). Top row: categories the policy was trained
    on; bottom row: categories it never saw. Mean +- std over seeds.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str or None. Path of the saved figure, or None if the runs have no evaluation-loss columns
        (runs made before they were logged).
    """
    first_metrics = next(iter(runs_by_method.values()))[0]["metrics"]
    if "seen_value_loss" not in first_metrics:
        print("No evaluation-loss columns in metrics.csv (older runs); skipping evaluation-loss plot.")
        return None
    metric_columns = [("value_loss", "Evaluation critic loss (MSE, log scale)", True),
                      ("episode_return", "Evaluation episode return", False),
                      ("cbf_penalty", "Evaluation CBF penalty per step (lower = safer)", False)]
    split_rows = [("seen", "trained-on categories"), ("heldout", "never-trained-on categories")]
    figure, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for row_index, (split_prefix, split_title) in enumerate(split_rows):
        for column_index, (metric_name, metric_title, use_log_scale) in enumerate(metric_columns):
            axis = axes[row_index, column_index]
            for method_name, run_list in runs_by_method.items():
                training_steps, values = stack_over_seeds(run_list, f"{split_prefix}_{metric_name}")
                mean_values, std_values = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
                axis.plot(training_steps, mean_values, color=method_color(method_name),
                          label=method_label(method_name), linewidth=2)
                axis.fill_between(training_steps, mean_values - std_values, mean_values + std_values,
                                  color=method_color(method_name), alpha=0.2)
            if use_log_scale:
                axis.set_yscale("log")
            axis.set_title(f"{metric_title} - {split_title}", fontsize=10)
            axis.grid(alpha=0.3)
            format_steps_axis(axis)
            if row_index == 1:
                axis.set_xlabel("training environment steps")
    axes[0, 0].legend(fontsize=8, loc="best")
    figure.suptitle(f"Evaluation losses ({space_dim}D, unfiltered policy, mean +- std over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "evaluation_losses.png")


# ====================================================================== summary table
def write_summary_csv(runs_by_method, space_dim, results_dir):
    """Write the mean and 95% bootstrap CI over seeds of the main metrics per method.

    Uses final_evaluation.csv (200+ episodes per category, filter off AND on) when available;
    runs without it fall back to the last row of metrics.csv (filter off only, few episodes).

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved CSV. One row per (method, split, filter) with columns method, split,
        filter, source, num_seeds, then <metric>_mean, <metric>_ci_low, <metric>_ci_high.
    """
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, "summary.csv")
    summary_rows = []
    for method_name, run_list in runs_by_method.items():
        final_runs = [run for run in run_list if run["final_rows"]]
        for split_name in ("seen", "heldout"):
            for filter_state in ("off", "on"):
                if final_runs:
                    source = "final_evaluation"
                    per_seed = {metric_name: [final_group_mean(run["final_rows"], split_name, filter_state, metric_name)
                                              if metric_name in run["final_rows"][0] else float("nan")
                                              for run in final_runs]
                                for metric_name in SUMMARY_METRICS}
                    num_seeds = len(final_runs)
                elif filter_state == "off":
                    source = "metrics_last_row"
                    per_seed = {metric_name: [run["metrics"].get(f"{split_name}_{metric_name}", [np.nan])[-1]
                                              for run in run_list]
                                for metric_name in SUMMARY_METRICS}
                    num_seeds = len(run_list)
                else:
                    continue
                row = {"method": method_name, "split": split_name, "filter": filter_state,
                       "source": source, "num_seeds": num_seeds}
                for metric_name in SUMMARY_METRICS:
                    mean_value, low, high = bootstrap_mean_ci(per_seed[metric_name])
                    row[f"{metric_name}_mean"] = mean_value
                    row[f"{metric_name}_ci_low"] = low
                    row[f"{metric_name}_ci_high"] = high
                summary_rows.append(row)
    with open(output_path, "w", newline="") as output_file:
        csv_writer = csv.DictWriter(output_file, fieldnames=list(summary_rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(summary_rows)
    return output_path


# ====================================================================== per-run evaluation report
TABLE_METRICS = ("safe_success", "goal_rate", "collision_rate", "timeout_rate", "violation_rate",
                 "violation_magnitude", "intervention_magnitude", "path_efficiency", "spl")


def plot_evaluation(result_rows, run_name, output_path):
    """Report figure: per-category bar charts with the CBF filter off (raw policy) vs. on.

    Four panels (safe success, collision rate, CBF violation rate, path efficiency). Held-out
    categories (never trained on) are shaded gray. A small gap between the "off" and "on" bars means the policy
    has internalized safe behavior.

    Args:
        result_rows: list of dicts as built in main(): keys category, split ("seen"/"heldout"),
            filter ("on"/"off") and the metrics returned by run_episodes.
        run_name: str. Used in the figure title.
        output_path: str. PNG path to write (folders are created).

    Returns:
        str. The output path.
    """
    import matplotlib.pyplot as plt

    category_names = list(dict.fromkeys(row["category"] for row in result_rows))
    heldout_names = {row["category"] for row in result_rows if row["split"] == "heldout"}
    positions = np.arange(len(category_names))
    bar_width = 0.38
    metric_panels = [("safe_success", "Safe success rate (higher is better)"),
                     ("collision_rate", "Collision rate (lower is better)"),
                     ("timeout_rate", "Timeout rate (lower is better)"),
                     ("violation_rate", "CBF violation rate (lower is better)"),
                     ("path_efficiency", "Path efficiency of successful episodes (higher is better)"),
                     ("spl", "Success weighted by path length (higher is better)")]
    metric_panels = [panel for panel in metric_panels if panel[0] in result_rows[0]]
    num_columns = int(np.ceil(len(metric_panels) / 2))
    figure, axes = plt.subplots(2, num_columns, figsize=(7 * num_columns, 8), squeeze=False)
    for unused_axis in axes.ravel()[len(metric_panels):]:
        unused_axis.set_visible(False)

    for axis, (metric_name, metric_title) in zip(axes.ravel(), metric_panels):
        for bar_offset, filter_state, hatch, color, label in (
                (-bar_width / 2, "off", "//", "tab:orange", "CBF filter OFF (raw policy)"),
                (bar_width / 2, "on", "", "tab:blue", "CBF filter ON")):
            values = [next(row[metric_name] for row in result_rows
                           if row["category"] == category_name and row["filter"] == filter_state)
                      for category_name in category_names]
            axis.bar(positions + bar_offset, values, bar_width, color=color, hatch=hatch,
                     edgecolor="black", label=label)
        for category_position, category_name in enumerate(category_names):
            if category_name in heldout_names:  # gray = not trained on
                axis.axvspan(category_position - 0.5, category_position + 0.5, color="gray", alpha=0.15)
        axis.set_xticks(positions)
        axis.set_xticklabels(category_names, rotation=30, ha="right", fontsize=8)
        axis.set_title(metric_title, fontsize=10)
        axis.set_ylim(0, 1.05)
        axis.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    figure.suptitle(f"Evaluation of {run_name}", y=1.0)
    figure.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def write_latex_table(result_rows, run_name, num_episodes, output_path):
    """Write the evaluation table as a LaTeX table (booktabs style) for the report.

    Args:
        result_rows: list of dicts as built in main().
        run_name: str. Used in the caption.
        num_episodes: int. Episodes per category (stated in the caption).
        output_path: str. .tex path to write (folders are created).

    Returns:
        str. The output path. The file contains one table environment; add
        \\usepackage{booktabs} to the report preamble.
    """
    def escape(text):
        """Args:
            text: str. Plain text.

        Returns:
            str. Text with underscores escaped for LaTeX.
        """
        return text.replace("_", "\\_")

    table_metrics = [metric_name for metric_name in TABLE_METRICS if metric_name in result_rows[0]]
    titles = {"safe_success": "Safe succ.", "goal_rate": "Goal", "collision_rate": "Collision",
              "timeout_rate": "Timeout", "violation_rate": "Viol. rate", "violation_magnitude": "Viol. mag.",
              "intervention_magnitude": "Interv.", "path_efficiency": "Path eff.", "spl": "SPL"}
    column_titles = ["Category", "Filter"] + [titles[metric_name] for metric_name in table_metrics]
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{Evaluation of {escape(run_name)} ({num_episodes} episodes per category). "
             f"Filter on/off: whether the CBF safety filter is executed at test time. "
             f"* marks held-out categories.}}",
             "\\begin{tabular}{ll" + "r" * (len(column_titles) - 2) + "}",
             "\\toprule", " & ".join(column_titles) + " \\\\", "\\midrule"]
    previous_split = result_rows[0]["split"]
    for row in result_rows:
        if row["split"] != previous_split:
            lines.append("\\midrule")
            previous_split = row["split"]
        category_label = escape(row["category"]) + ("*" if row["split"] == "heldout" else "")
        metric_cells = []
        for metric_name in table_metrics:
            value = row[metric_name]
            digits = 3 if metric_name in ("violation_magnitude", "intervention_magnitude") else 2
            metric_cells.append("--" if np.isnan(value) else f"{value:.{digits}f}")
        lines.append(" & ".join([category_label, row["filter"]] + metric_cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as output_file:
        output_file.write("\n".join(lines) + "\n")
    return output_path


# ====================================================================== protocol comparison
def metric_values(per_seed_rows, category_name, filter_state, metric_name):
    """Collect one metric of one category across seeds.

    Args:
        per_seed_rows: list (one per seed) of row lists from read_final_evaluation_csv.
        category_name: str. Category to look up.
        filter_state: str. "off" (raw policy) or "on" (CBF filter executed).
        metric_name: str. Column of final_evaluation.csv.

    Returns:
        np.ndarray, shape (num_seeds,). The values (NaN where the metric is undefined).
    """
    return np.array([row.get(metric_name, np.nan) for rows in per_seed_rows for row in rows
                     if row["category"] == category_name and row["filter"] == filter_state], dtype=float)


def mean_of(values):
    """Args:
        values: np.ndarray. Per-seed values, possibly containing NaN.

    Returns:
        float. NaN-ignoring mean, NaN if there is no valid value.
    """
    return float("nan") if values.size == 0 or np.all(np.isnan(values)) else float(np.nanmean(values))


def std_of(values):
    """Args:
        values: np.ndarray. Per-seed values, possibly containing NaN.

    Returns:
        float. NaN-ignoring standard deviation, NaN if there is no valid value.
    """
    return float("nan") if values.size == 0 or np.all(np.isnan(values)) else float(np.nanstd(values))


def plot_protocol_comparison(results, space_dim, results_dir):
    """Bars per category comparing the two policies (rows: filter off / on).

    Panels: safe success, collision rate, timeout rate, CBF violation rate. Error bars are 95%
    bootstrap intervals over seeds.
    Gray background marks categories that neither policy was trained on.

    Args:
        results: dict policy_name -> list (one per seed) of final-evaluation row lists
            (run_protocol.load_protocol_results).
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure.
    """
    import matplotlib.pyplot as plt
    category_names = [category.name for category in ALL_CATEGORIES]
    positions = np.arange(len(category_names))
    policy_names = list(results)
    bar_width = 0.8 / len(policy_names)
    colors = {"sparse_only": "tab:orange", "curriculum": "tab:blue"}
    metric_panels = [("safe_success", "Safe success rate (higher is better)"),
                     ("collision_rate", "Collision rate (lower is better)"),
                     ("timeout_rate", "Timeout rate (lower is better)"),
                     ("violation_rate", "CBF violation rate (lower is better)")]
    figure, axes = plt.subplots(2, 4, figsize=(24, 8), squeeze=False)
    for row_index, filter_state in enumerate(("off", "on")):
        for column_index, (metric_name, metric_title) in enumerate(metric_panels):
            axis = axes[row_index, column_index]
            for policy_index, policy_name in enumerate(policy_names):
                bars = [ci_error_bar(metric_values(results[policy_name], name, filter_state, metric_name))
                        for name in category_names]
                means = [bar[0] for bar in bars]
                error_lengths = np.array([bar[1] for bar in bars]).T
                offset = (policy_index - (len(policy_names) - 1) / 2) * bar_width
                axis.bar(positions + offset, means, bar_width, yerr=error_lengths, capsize=2,
                         color=colors[policy_name], edgecolor="black",
                         label=METHOD_LABELS.get(policy_name, policy_name))
            for category_position, category_name in enumerate(category_names):
                if category_name.startswith("heldout"):
                    axis.axvspan(category_position - 0.5, category_position + 0.5, color="gray", alpha=0.12)
            axis.set_xticks(positions)
            axis.set_xticklabels(category_names, rotation=30, ha="right", fontsize=8)
            axis.set_title(f"{metric_title}\nCBF filter {filter_state.upper()}", fontsize=10)
            axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    figure.suptitle(f"Sparse-only vs. curriculum training ({space_dim}D, mean and 95% bootstrap CI over seeds; "
                    f"gray = never trained on by either policy)", y=1.0)
    figure.tight_layout()
    return save_figure(figure, results_dir, "protocol_comparison.png")


def make_all_plots(runs_dir, space_dim, results_dir, method_names=None):
    """Load every run of one dimension and write all figures and the summary table.

    Args:
        runs_dir: str. Folder containing dim2/, dim3/ (each with <method>/seed*/).
        space_dim: int. 2 or 3.
        results_dir: str. Output folder (created if needed).
        method_names: optional iterable of method names to include. When provided, only
            those directories under runs_dir/dim<space_dim>/ are discovered.

    Returns:
        list[str]. Paths of the saved files (empty if no run was found).
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN means are expected early on
    runs_by_method = discover_runs(runs_dir, space_dim, method_names=method_names)
    if not runs_by_method:
        print(f"No runs found in {runs_dir}/dim{space_dim}/*/seed*/metrics.csv")
        return []
    print("Found runs:", {method: len(run_list) for method, run_list in runs_by_method.items()})

    saved_paths = []
    plot_functions = (plot_learning_curves, plot_heldout_generalization, plot_curriculum_behavior,
                      plot_filter_gap, plot_safety_vs_efficiency, plot_training_losses,
                      plot_evaluation_losses)
    for plot_function in plot_functions:
        saved_path = plot_function(runs_by_method, space_dim, results_dir)
        if saved_path:
            saved_paths.append(saved_path)
            print("saved", saved_path)
    summary_path = write_summary_csv(runs_by_method, space_dim, results_dir)
    saved_paths.append(summary_path)
    print("saved", summary_path)
    from src.report import write_comparison_report   # imported here: report.py imports this module
    for report_path in write_comparison_report(runs_by_method, space_dim, results_dir):
        saved_paths.append(report_path)
        print("saved", report_path)
    return saved_paths


def main():
    """Command-line entry point: load all runs of one dimension and write every figure.

    Args:
        None (reads --runs_dir, --space_dim and --results_dir from the command line).

    Returns:
        None. Prints the path of each saved file.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs/experiments",
                        help="folder containing dim2/, dim3/ (each with <method>/seed*/)")
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--results_dir", default=None,
                        help="where figures are saved (default: mirror of <runs_dir>/dim<D> under results/)")
    arguments = parser.parse_args()
    results_dir = arguments.results_dir or results_directory_for(
        os.path.join(arguments.runs_dir, f"dim{arguments.space_dim}"))
    if not make_all_plots(arguments.runs_dir, arguments.space_dim, results_dir):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
