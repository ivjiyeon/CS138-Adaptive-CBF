"""Plots over trained runs: multi-run comparison figures, per-run evaluation report, protocol figure.

Used by evaluate.py (per-run report), run_protocol.py (protocol figure) and as a command line tool:

    python -m src.plotting --runs_dir runs/experiments --space_dim 2
    # reads   runs/experiments/dim2/<method>/seed*/{metrics.csv,train_losses.csv,final_evaluation.csv}
    # writes  results/experiments/dim2/   (mirrors the runs folder, see src/paths.py)

Files written for a dim<D> results folder:
    learning_curve_training.png   safe success / collision / violation rate on the TRAINING categories vs. steps
    category_rates.png              final-evaluation safe success and collision rate per category (selected filter)
    rewards.png                   total reward per step (task + CBF terms) vs. training steps
    heldout_generalization.png    final performance on each never-trained-on category (200-episode evaluation)
    curriculum_behavior.png       sampling probabilities and per-category violation rate over time
    filter_gap.png                policy with CBF filter on vs. off
    safety_vs_efficiency.png      safe success vs. path efficiency / goal rate
    training_losses.png           PPO policy / value loss, entropy, KL, clip fraction, rewards
    evaluation_losses.png         critic loss, episode return and CBF penalty
    summary.csv                   final mean +- std of the main metrics per method
    experiments_report.md         Markdown report (tables, differences, p-values), see src/legacy/report.py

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
from src.curricula.staged import TIERS
from src.curricula.skills import SKILLS
from src.paths import results_directory_for

METHOD_ORDER = ["rl", "cbf", "cbf_fixed", "cbf_adaptive", "cbf_learnability", "cbf_adaptive_pref", "sparse_only", "curriculum"]
METHOD_LABELS = {
    "rl": "Standard RL",
    "cbf": "CBF + uniform",
    "cbf_fixed": "CBF-RL + fixed curriculum",
    "cbf_adaptive": "CBF-RL + adaptive curriculum",
    "cbf_adaptive_v5": "CBF + adaptive V5",
    "cbf_learnability": "CBF + continuous learnability",
    "cbf_progress": "CBF-aware learning progress",
    "cbf_adaptive_pref": "CBF-RL + adaptive curriculum + adaptive safety",
    "sparse_only": "Stage 1: sparse only",
    "curriculum": "Stage 2: + adaptive curriculum (continued from stage 1)",
}
# Methods drawn in the comparison figures unless --methods says otherwise.
DEFAULT_GRAPH_METHODS = ("cbf", "cbf_learnability")
# Optional via --methods: "rl", "cbf_fixed", "cbf_adaptive", "cbf_adaptive_pref"
SUMMARY_METRICS = ("safe_success", "collision_rate", "goal_rate",
                   "violation_rate", "violation_magnitude", "path_efficiency")
FINAL_EVALUATION_METRICS = ("violation_rate", "violation_magnitude", "intervention_magnitude",
                            "collision_rate", "goal_rate", "timeout_rate", "safe_success", "path_efficiency",
                            "near_obstacle_share", "violation_rate_near", "episode_violation_rate")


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
                row[column_name] = float(row[column_name] or "nan")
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
            stage_path = os.path.join(seed_directory, "curriculum.csv")
            probe = os.path.join(seed_directory, "difficulty.csv")
            on_probe = os.path.join(seed_directory, "difficulty_on.csv")
            run_list.append({
                "stages": read_metrics_csv(stage_path) if os.path.isfile(stage_path) else None,
                "on_probe": read_metrics_csv(on_probe) if os.path.isfile(on_probe) else None,
                "probe": read_metrics_csv(probe) if os.path.isfile(probe) else None,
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
    fixed_colors = {
        "cbf_progress": "#278456",
        "cbf": "#166690",
        "cbf_learnability": "#cd571e",
        "cbf_adaptive": "#bf501f",
        "cbf_adaptive_v5": "#77539c",
        "cbf_fixed": "#308458",
        "sparse_only": "tab:orange",
        "curriculum": "tab:blue",
    }  # same as the protocol bars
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
def selected_filter(runs_by_method):
    return next(iter(runs_by_method.values()))[0].get("filter_state", "off")


def plot_learning_curves(runs_by_method, space_dim, results_dir, split="seen"):
    """Learning curves on the TRAINING categories: safe success, collision rate, CBF violation rate.

    Lines are the mean over seeds, shaded bands are +-1 standard deviation. Values come from the
    selected policy evaluated periodically during training on the categories it is trained on
    (the "seen" columns of metrics.csv). Held-out categories are shown in heldout_generalization.png.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Only used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure (learning_curve_training.png).
    """
    suite = "reference" if split == "seen" else "held-out"
    metric_panels = [("safe_success", "Safe success rate"),
                     ("collision_rate", "Collision rate"),
                     ("violation_rate", "CBF violation rate")]
    figure, axes = plt.subplots(1, len(metric_panels), figsize=(15, 4.6), sharex=True)
    for axis, (metric_name, metric_title) in zip(axes, metric_panels):
        for method_name, run_list in runs_by_method.items():
            training_steps, values = stack_over_seeds(run_list, f"{split}_{metric_name}")
            mean_values, std_values = values.mean(axis=0), values.std(axis=0)
            axis.plot(training_steps, mean_values, color=method_color(method_name),
                      label=method_label(method_name), linewidth=2)
            axis.fill_between(training_steps, mean_values - std_values, mean_values + std_values,
                              color=method_color(method_name), alpha=0.2)
        axis.set_title(f"{metric_title} · {suite}")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.3)
        format_steps_axis(axis)
        axis.set_xlabel("training environment steps")
    axes[0].legend(fontsize=8, loc="best")
    figure.suptitle(f"Learning curves on {suite} categories ({space_dim}D, filter {selected_filter(runs_by_method)}, "
                    f"mean +- std over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "learning_curve_training.png" if split == "seen" else "learning_curve_heldout.png")


# ====================================================================== plot 2
def plot_heldout_curves(runs_by_method, space_dim, results_dir):
    return plot_learning_curves(runs_by_method, space_dim, results_dir, split="heldout")


def plot_early_updates(runs_by_method, space_dim, results_dir):
    """Show raw update means and seed variation around 200k steps."""
    if not all(run["train_losses"] for runs in runs_by_method.values() for run in runs):
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    panels = [("value_loss","Value loss"), ("mean_task_reward","Mean task reward"),
              ("approx_kl","Approximate KL"), ("clip_fraction","Clip fraction")]
    for axis, (key, label) in zip(axes.flat, panels):
        for name, runs in runs_by_method.items():
            if key not in runs[0]["train_losses"]:
                plt.close(fig)
                return
            steps, values = stack_training_losses(runs, key, 1)
            keep = steps <= 400000
            mean, sd = values.mean(0)[keep], values.std(0)[keep]
            axis.plot(steps[keep], mean, color=method_color(name), label=method_label(name))
            axis.fill_between(steps[keep], mean-sd, mean+sd, color=method_color(name), alpha=.15)
        if steps[-1] >= 200000:
            axis.axvline(200000, ls=":", color=".35")
        format_steps_axis(axis)
        axis.set(title=label, xlabel="Training steps")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Early PPO updates · unsmoothed mean ± SD across seeds")
    return save_figure(fig, results_dir, "early_updates.png")


def final_values_per_seed(run_list, category_name, filter_state, metric_name):
    """One final-evaluation value per seed for a (category, filter) cell.

    Args:
        run_list: list of run dicts from discover_runs for one method.
        category_name: str. Category name, e.g. "heldout_big".
        filter_state: str. "off" (raw policy action executed) or "on" (CBF filter executed too).
        metric_name: str. One of FINAL_EVALUATION_METRICS.

    Returns:
        np.ndarray, shape (num_seeds_with_final_evaluation,). Values of the seeds that have a
        final_evaluation.csv (empty if none has).
    """
    values = []
    for run in run_list:
        if not run["final_rows"]:
            continue
        for row in run["final_rows"]:
            if row["category"] == category_name and row["filter"] == filter_state:
                values.append(row[metric_name])
    return np.array(values, dtype=float)


def plot_heldout_generalization(runs_by_method, space_dim, results_dir):
    """Grouped bars: safe success and CBF violation rate on each held-out category (selected filter).

    Uses final_evaluation.csv (many episodes per category on fixed layouts) when
    every run has one. Otherwise it falls back to the LAST periodic evaluation of metrics.csv, which
    only uses a few episodes per category and is therefore much noisier. Error bars are the
    standard deviation over seeds.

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
    use_final_evaluation = all(run["final_rows"] for run_list in runs_by_method.values() for run in run_list)
    figure, axes = plt.subplots(1, len(metric_panels), figsize=(14, 5))
    num_methods = len(runs_by_method)
    bar_width = 0.8 / num_methods

    for axis, (metric_name, metric_title) in zip(axes, metric_panels):
        for method_index, (method_name, run_list) in enumerate(runs_by_method.items()):
            means, stds = [], []
            for category_name in category_names:
                if use_final_evaluation:
                    final_values = final_values_per_seed(run_list, category_name, selected_filter(runs_by_method), metric_name)
                else:
                    final_values = [run["metrics"][f"{metric_name}_{category_name}"][-1] for run in run_list]
                means.append(np.mean(final_values))
                stds.append(np.std(final_values))
            positions = np.arange(len(category_names)) + (method_index - (num_methods - 1) / 2) * bar_width
            axis.bar(positions, means, bar_width, yerr=stds, capsize=3,
                     color=method_color(method_name), label=method_label(method_name))
        axis.set_xticks(np.arange(len(category_names)))
        axis.set_xticklabels(category_names)
        axis.set_title(metric_title)
        if metric_name == "safe_success":
            axis.set_ylim(0, 1.05)
        else:  # violation rates are small: scale the axis to the data
            axis.set_ylim(0, max(0.1, 1.4 * max(bar.get_height() + 0.04 for bar in axis.patches)))
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    source = (f"final evaluation, filter {selected_filter(runs_by_method)}" if use_final_evaluation
              else "last periodic evaluation (few episodes, noisy)")
    figure.suptitle(f"Generalization to held-out environments ({space_dim}D, {source}; mean +- std over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "heldout_generalization.png")


def plot_category_rates(runs_by_method, space_dim, results_dir):
    """Final-evaluation safe success and collision rate per category with the selected CBF filter setting.

    Columns: safe success rate, collision rate. Bars: one per method; error bars are the standard
    deviation over seeds; held-out categories are shaded gray.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title.
        results_dir: str. Output folder.

    Returns:
        str or None. Path of category_rates.png, or None if no run has a final_evaluation.csv.
    """
    if not any(run["final_rows"] for run_list in runs_by_method.values() for run in run_list):
        print("No final_evaluation.csv found; skipping category_rates.png.")
        return None
    category_names = [category.name for category in ALL_CATEGORIES]
    metric_panels = [("safe_success", "Safe success rate (higher is better)"),
                     ("collision_rate", "Collision rate (lower is better)")]
    figure, axes = plt.subplots(1, len(metric_panels), figsize=(15, 4.6), squeeze=False)
    num_methods = len(runs_by_method)
    bar_width = 0.8 / num_methods
    filter_state = selected_filter(runs_by_method)
    for column_index, (metric_name, metric_title) in enumerate(metric_panels):
        axis = axes[0, column_index]
        for method_index, (method_name, run_list) in enumerate(runs_by_method.items()):
            means = [np.nanmean(final_values_per_seed(run_list, name, filter_state, metric_name))
                     for name in category_names]
            stds = [np.nanstd(final_values_per_seed(run_list, name, filter_state, metric_name))
                    for name in category_names]
            positions = np.arange(len(category_names)) + (method_index - (num_methods - 1) / 2) * bar_width
            axis.bar(positions, means, bar_width, yerr=stds, capsize=2, color=method_color(method_name),
                     label=method_label(method_name))
        for position, name in enumerate(category_names):
            if name.startswith("heldout"):
                axis.axvspan(position - 0.5, position + 0.5, color="gray", alpha=0.12)
        axis.set_xticks(np.arange(len(category_names)))
        axis.set_xticklabels(category_names, rotation=30, ha="right", fontsize=8)
        axis.set_title(f"{metric_title}\nCBF filter {filter_state.upper()}", fontsize=10)
        if metric_name == "safe_success":
            axis.set_ylim(0, 1.05)
        else:
            axis.set_ylim(0, max(0.05, 1.3 * max(bar.get_height() + 0.03 for bar in axis.patches
                                                  if bar.get_width() < 1.0)))
        axis.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    figure.suptitle(f"Final evaluation rates ({space_dim}D, mean +- std over seeds; "
                    f"gray = held-out categories, never trained on)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "category_rates.png")


def plot_rate_figures(runs_by_method, space_dim, results_dir):
    if not all(run.get("probe") for runs in runs_by_method.values() for run in runs):
        print("Run python -m src.diagnostics.sweep on the dimension directory for continuous rates.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for axis, key, title in zip(axes, ["safe_success", "collision_rate"], ["Safe success", "Collision"]):
        for method, runs in runs_by_method.items():
            levels = runs[0]["probe"]["difficulty"]
            values = np.stack([run["probe"][key] for run in runs])
            mean, spread = values.mean(0), values.std(0)
            axis.plot(levels, mean, "o-", color=method_color(method), label=method_label(method))
            axis.fill_between(levels, mean-spread, mean+spread, alpha=.15, color=method_color(method))
        axis.set(xlim=(0,1), ylim=(0,1), xlabel="Difficulty", ylabel="Rate", title=title)
        axis.grid(alpha=.2)
        axis.legend(fontsize=9)
    fig.suptitle(f"Continuous difficulty sweep · {space_dim}D · filter {selected_filter(runs_by_method)} · mean ± SD across seeds")
    return save_figure(fig, results_dir, "rate_figures.png")


def plot_rewards(runs_by_method, space_dim, results_dir, smoothing_window=5):
    """One combined graph of the total reward per step (task + CBF terms) during training.

    mean_step_reward of train_losses.csv is the average reward of every environment step of a PPO
    rollout, i.e. exactly what the agent maximizes (task reward + cbf_reward_weight * CBF reward
    [+ preference reward]). Lines are the mean over seeds, bands +-1 standard deviation.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title.
        results_dir: str. Output folder.
        smoothing_window: int. Moving-average window in PPO updates.

    Returns:
        str or None. Path of rewards.png, or None if no run has a train_losses.csv.
    """
    methods_with_losses = {name: [run for run in run_list if run["train_losses"]]
                           for name, run_list in runs_by_method.items()}
    methods_with_losses = {name: run_list for name, run_list in methods_with_losses.items() if run_list}
    if not methods_with_losses:
        print("No train_losses.csv found; skipping rewards.png.")
        return None
    figure, axis = plt.subplots(figsize=(9, 5))
    for method_name, run_list in methods_with_losses.items():
        training_steps, values = stack_training_losses(run_list, "mean_step_reward", smoothing_window)
        mean_values, std_values = values.mean(axis=0), values.std(axis=0)
        axis.plot(training_steps, mean_values, color=method_color(method_name),
                  label=method_label(method_name), linewidth=2)
        axis.fill_between(training_steps, mean_values - std_values, mean_values + std_values,
                          color=method_color(method_name), alpha=0.2)
    axis.set_xlabel("training environment steps")
    axis.set_ylabel("total reward per step (task + CBF terms)")
    axis.set_title(f"Total training reward ({space_dim}D, mean +- std over seeds, "
                   f"moving average over {smoothing_window} updates)", fontsize=10)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    format_steps_axis(axis)
    figure.tight_layout()
    return save_figure(figure, results_dir, "rewards.png")


# ====================================================================== plot 3
def plot_stages(runs_by_method, results_dir):
    """Compare the requested episode mix to the actual fraction of PPO steps."""
    fig, axes = plt.subplots(len(runs_by_method), 2, figsize=(11, 2.7*len(runs_by_method)),
                             squeeze=False, layout="constrained")
    colors = ("#276e83", "#e4ae43", "#a84439")
    for (name, runs), (left, right) in zip(runs_by_method.items(), axes):
        steps = runs[0]["stages"]["step"]
        tiers, palette = TIERS, colors
        width = len(SKILLS) if "prob_skill_sparse" in runs[0]["stages"] else 3
        mix = np.mean([[r["stages"]["prob_"+tier] for tier in tiers] for r in runs], axis=0)
        left.stackplot(steps, mix, colors=palette, labels=tiers, step="post")
        left.set_ylabel(method_label(name), fontsize=9)
        left.set(xlabel="Training steps", ylim=(0,1))
        format_steps_axis(left)
        totals = np.array([[r["metrics"][f"steps_difficulty_bin{i}"][-1] for i in range(width*len(tiers))] for r in runs])
        shares = totals.reshape(len(runs),len(tiers),width).sum(axis=2)/totals.sum(axis=1,keepdims=True)
        right.bar(tiers, shares.mean(axis=0), yerr=shares.std(axis=0), color=palette, capsize=3)
        right.set_ylim(0,1)
    axes[0,0].set_title("Episode sampling probability · mean over seeds")
    axes[0,1].set_title("Share of PPO steps · mean ± SD")
    return save_figure(fig, results_dir, "curriculum_behavior.png")


def plot_curriculum_behavior(runs_by_method, space_dim, results_dir):
    if all(r.get("stages") for runs in runs_by_method.values() for r in runs):
        return plot_stages(runs_by_method, results_dir)
    prefix = "sampling_prob_difficulty_bin"
    continuous = {name: runs for name, runs in runs_by_method.items()
                  if prefix+"0" in runs[0]["metrics"]}
    if not continuous:
        return plot_discrete_behavior(runs_by_method, space_dim, results_dir)
    fig, axes = plt.subplots(len(continuous), 1, figsize=(10, 3.7*len(continuous)),
                             squeeze=False, layout="constrained")
    for (name, runs), (axis,) in zip(continuous.items(), axes):
        count = sum(key.startswith(prefix) for key in runs[0]["metrics"])
        rows = []
        for index in range(count):
            steps, values = stack_over_seeds(runs, prefix+str(index))
            rows.append(values.mean(0))
        ratios = np.asarray(rows)*count
        spread = max(.05, np.abs(ratios-1).max())
        mesh = axis.pcolormesh(steps, (np.arange(count)+.5)/count, ratios, shading="nearest",
                               cmap="RdBu_r", vmin=1-spread, vmax=1+spread)
        axis.set(title=method_label(name), xlabel="Training steps", ylabel="Count level" if "filter_on" in runs[0]["metrics"] else "Difficulty")
        format_steps_axis(axis)
        fig.colorbar(mesh, ax=axis, label="Probability / uniform probability")
    fig.suptitle("Sampling probabilities at evaluation checkpoints · mean across seeds")
    return save_figure(fig, results_dir, "curriculum_behavior.png")


def plot_discrete_behavior(runs_by_method, space_dim, results_dir):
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
    adaptive_methods = [name for name in runs_by_method if "adaptive" in name and name != "rl"]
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
        probability_axis.set_title(f"{method_label(method_name)}: curriculum sampling distribution")
        probability_axis.legend(fontsize=8, loc="upper left", ncol=2)

        heatmap = heatmap_axis.imshow(np.array(violation_series), aspect="auto", origin="lower",
                                      extent=[training_steps[0], training_steps[-1],
                                              -0.5, len(category_names) - 0.5],
                                      cmap="magma_r")
        heatmap_axis.set_yticks(range(len(category_names)))
        heatmap_axis.set_yticklabels(category_names)
        heatmap_axis.set_title(f"CBF violation rate per category (filter {selected_filter(runs_by_method)})")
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
    over the categories of each split and then over seeds (error bars: std over seeds).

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

    split_rows = [("seen", "reference categories"), ("heldout", "held-out categories")]
    metric_panels = [("safe_success", "Safe success rate"), ("violation_rate", "CBF violation rate")]
    figure, axes = plt.subplots(len(split_rows), len(metric_panels), figsize=(14, 8), squeeze=False)
    method_names = list(methods_with_final)
    positions = np.arange(len(method_names))
    bar_width = 0.38

    for row_index, (split_name, split_title) in enumerate(split_rows):
        for column_index, (metric_name, metric_title) in enumerate(metric_panels):
            axis = axes[row_index, column_index]
            for filter_offset, filter_state, hatch in ((-bar_width / 2, "on", ""), (bar_width / 2, "off", "//")):
                means, stds = [], []
                for method_name in method_names:
                    per_seed_values = [final_group_mean(run["final_rows"], split_name, filter_state, metric_name)
                                       for run in methods_with_final[method_name]]
                    means.append(np.nanmean(per_seed_values))
                    stds.append(np.nanstd(per_seed_values))
                axis.bar(positions + filter_offset, means, bar_width, yerr=stds, capsize=3, hatch=hatch,
                         color=[method_color(name) for name in method_names],
                         edgecolor="black", linewidth=0.6)
            axis.set_xticks(positions)
            axis.set_xticklabels([method_label(name).replace(" + ", "\n+ ") for name in method_names],
                                 fontsize=7)
            axis.set_title(f"{metric_title} - {split_title}")
            axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=0.3)

    # legend explains the hatch pattern (solid = filter on, hatched = filter off)
    solid_patch = plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="black")
    hatched_patch = plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="black", hatch="//")
    axes[0, 0].legend([solid_patch, hatched_patch], ["CBF filter ON", "CBF filter OFF (raw policy)"],
                      fontsize=8, loc="best")
    figure.suptitle(f"Does the policy rely on the safety filter? ({space_dim}D, mean +- std over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "filter_gap.png")


# ====================================================================== plot 6
def plot_safety_vs_efficiency(runs_by_method, space_dim, results_dir):
    """Scatter plots of the safety / task-performance trade-off (held-out categories).

    Left:  path efficiency vs. safe success rate (is safety bought with detours?).
    Right: goal rate vs. safe success rate (points far below the diagonal reach the goal
           but violate safety).
    One small marker per seed, one large marker per method mean. Uses the last evaluation
    of metrics.csv (selected policy, averaged over held-out categories).

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the title and file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved figure.
    """
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [("heldout_path_efficiency", "Path efficiency (straight-line / travelled)"),
              ("heldout_goal_rate", "Goal success rate (any safety outcome)")]

    for axis, (horizontal_column, horizontal_title) in zip(axes, panels):
        for method_name, run_list in runs_by_method.items():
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
              ("mean_cbf_reward", "Mean per-step CBF reward (<= 0)", False)]
    figure, axes = plt.subplots(2, 4, figsize=(20, 8), sharex=True)
    for axis, (column_name, panel_title, use_log_scale) in zip(axes.ravel(), panels):
        for method_name, run_list in methods_with_losses.items():
            training_steps, values = stack_training_losses(run_list, column_name, smoothing_window)
            mean_values, std_values = values.mean(axis=0), values.std(axis=0)
            axis.plot(training_steps, mean_values, color=method_color(method_name),
                      label=method_label(method_name), linewidth=1.8)
            axis.fill_between(training_steps, mean_values - std_values, mean_values + std_values,
                              color=method_color(method_name), alpha=0.2)
        if use_log_scale:
            axis.set_yscale("log")
        axis.set_title(panel_title, fontsize=10)
        axis.grid(alpha=0.3)
        format_steps_axis(axis)
    for axis in axes[1]:
        axis.set_xlabel("training environment steps")
    axes[0, 0].legend(fontsize=7, loc="best")
    figure.suptitle(f"Training losses ({space_dim}D, mean +- std over seeds, "
                    f"moving average over {smoothing_window} updates)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "training_losses.png")


def plot_evaluation_losses(runs_by_method, space_dim, results_dir):
    """Evaluation-time losses of the selected policy during training.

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
    split_rows = [("seen", "reference categories"), ("heldout", "held-out categories")]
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
    figure.suptitle(f"Evaluation losses ({space_dim}D, filter {selected_filter(runs_by_method)}, mean +- std over seeds)")
    figure.tight_layout()
    return save_figure(figure, results_dir, "evaluation_losses.png")


# ====================================================================== summary table
def write_summary_csv(runs_by_method, space_dim, results_dir):
    """Write final mean and std (over seeds) of the main metrics per method.

    Args:
        runs_by_method: output of discover_runs.
        space_dim: int. Used in the file name.
        results_dir: str. Output folder.

    Returns:
        str. Path of the saved CSV. Columns: method, num_seeds, then
        <seen|heldout>_<metric>_<mean|std> for every metric in SUMMARY_METRICS.
    """
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, "summary.csv")
    summary_rows = []
    for method_name, run_list in runs_by_method.items():
        state = selected_filter(runs_by_method)
        final = all(run["final_rows"] for runs in runs_by_method.values() for run in runs)
        row = {"method": method_name, "num_seeds": len(run_list), "filter": state,
               "source": "final" if final else "checkpoint"}
        for split_prefix in ("seen", "heldout"):
            for metric_name in SUMMARY_METRICS:
                final_values = np.array([final_group_mean(run["final_rows"], split_prefix, state, metric_name)
                                         if final else run["metrics"][f"{split_prefix}_{metric_name}"][-1]
                                         for run in run_list])
                row[f"{split_prefix}_{metric_name}_mean"] = float(np.nanmean(final_values))
                row[f"{split_prefix}_{metric_name}_std"] = float(np.nanstd(final_values))
        summary_rows.append(row)
    with open(output_path, "w", newline="") as output_file:
        csv_writer = csv.DictWriter(output_file, fieldnames=list(summary_rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(summary_rows)
    return output_path


# ====================================================================== per-run evaluation report
TABLE_METRICS = ("safe_success", "goal_rate", "collision_rate", "timeout_rate", "violation_rate",
                 "violation_magnitude", "intervention_magnitude", "path_efficiency")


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
                     ("violation_rate", "CBF violation rate (lower is better)"),
                     ("path_efficiency", "Path efficiency of successful episodes (higher is better)")]
    figure, axes = plt.subplots(2, 2, figsize=(14, 8))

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

    column_titles = ["Category", "Filter", "Safe succ.", "Goal", "Collision", "Timeout",
                     "Viol. rate", "Viol. mag.", "Interv.", "Path eff."]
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
        for metric_name in TABLE_METRICS:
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

    Panels: safe success, collision, timeout, CBF violation rate (all steps) and CBF violation rate
    over near-obstacle steps only. Error bars are the std over seeds.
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
                     ("timeout_rate", "Timeout rate (stuck; lower is better)"),
                     ("violation_rate", "CBF violation rate, all steps\n(depends on outcome mix)"),
                     ("violation_rate_near", "CBF violation rate, near-obstacle steps only\n(exposure-normalised)")]
    first_rows = next(iter(results.values()))[0]   # drop panels missing in results of older code versions
    metric_panels = [panel for panel in metric_panels if panel[0] in first_rows[0]]
    figure, axes = plt.subplots(2, len(metric_panels), figsize=(5.2 * len(metric_panels), 8), squeeze=False)
    for row_index, filter_state in enumerate(("off", "on")):
        for column_index, (metric_name, metric_title) in enumerate(metric_panels):
            axis = axes[row_index, column_index]
            for policy_index, policy_name in enumerate(policy_names):
                means = [mean_of(metric_values(results[policy_name], name, filter_state, metric_name))
                         for name in category_names]
                stds = [std_of(metric_values(results[policy_name], name, filter_state, metric_name))
                        for name in category_names]
                offset = (policy_index - (len(policy_names) - 1) / 2) * bar_width
                axis.bar(positions + offset, means, bar_width, yerr=stds, capsize=2,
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
    figure.suptitle(f"Stage 1 (sparse only) vs. stage 2 (adaptive curriculum on top) ({space_dim}D, mean +- std "
                    f"over seeds; gray = held-out categories, never trained on)", y=1.0)
    figure.tight_layout()
    return save_figure(figure, results_dir, "protocol_comparison.png")


def make_all_plots(runs_dir, space_dim, results_dir, method_names=None, write_report=True, final_episodes=200, filter_state=None):
    """Load every run of one dimension and write all figures, the summary table and the report.

    Args:
        runs_dir: str. Folder containing dim2/, dim3/ (each with <method>/seed*/).
        space_dim: int. 2 or 3.
        results_dir: str. Output folder (created if needed).
        method_names: optional iterable of method names to include. None = DEFAULT_GRAPH_METHODS
            (CBF-RL, adaptive curriculum, and continuous learnability curriculum); if none of them
            exists in runs_dir (for example the protocol folders), every method found is used.
            Pass explicit names to choose others, e.g. ("rl", "cbf", "cbf_adaptive", "cbf_learnability").
        write_report: bool. Also write experiments_report.md (the protocol writes its own report).
        final_episodes: int. Episodes per category of the final evaluation, only quoted in the report.

    Returns:
        list[str]. Paths of the saved files (empty if no run was found).
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN means are expected early on
    runs_by_method = discover_runs(runs_dir, space_dim, method_names=method_names or DEFAULT_GRAPH_METHODS)
    if not runs_by_method and method_names is None:
        runs_by_method = discover_runs(runs_dir, space_dim)
    if not runs_by_method:
        print(f"No runs found in {runs_dir}/dim{space_dim}/*/seed*/metrics.csv")
        return []
    print("Found runs:", {method: len(run_list) for method, run_list in runs_by_method.items()})

    all_runs = [r for runs in runs_by_method.values() for r in runs]
    states = {"on" if "filter_on" in r["metrics"] else "off" for r in all_runs}
    if filter_state is None:
        if len(states) != 1:
            raise ValueError("Mixed checkpoint filter states. Select a filter explicitly.")
        filter_state = states.pop()
    curves_available = True
    for run in all_runs:
        run["filter_state"] = filter_state
        metrics = run["metrics"]
        if filter_state == "off" and "filter_on" in metrics:
            metrics.update({k[4:]:v for k,v in metrics.items() if k.startswith("off_")})
        if filter_state == "on":
            run["probe"] = run["on_probe"]
            if "filter_on" not in metrics:
                curves_available = False
                if not run["final_rows"]:
                    raise ValueError("Legacy checkpoints lack filter-on metrics and final evaluation")
    saved_paths = []
    saved_paths = []
    plot_functions = (plot_learning_curves, plot_heldout_curves, plot_early_updates, plot_category_rates, plot_rate_figures, plot_rewards, plot_heldout_generalization,
                      plot_curriculum_behavior, plot_filter_gap, plot_safety_vs_efficiency,
                      plot_training_losses, plot_evaluation_losses)
    if not curves_available:
        print("No filter-on checkpoint history. Using final evaluations only.")
        plot_functions = (plot_category_rates, plot_heldout_generalization, plot_filter_gap, plot_rate_figures)
    for plot_function in plot_functions:
        saved_path = plot_function(runs_by_method, space_dim, results_dir)
        if saved_path:
            saved_paths.append(saved_path)
            print("saved", saved_path)
    summary_path = write_summary_csv(runs_by_method, space_dim, results_dir)
    saved_paths.append(summary_path)
    print("saved", summary_path)
    if write_report:
        from src.legacy.report import write_experiments_report  # imported here: report.py imports this module
        report_path = write_experiments_report(runs_by_method, runs_dir, space_dim, results_dir, final_episodes)
        if report_path:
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
    parser.add_argument("--methods", nargs="+", default=None,
                        help="methods to draw (default: cbf cbf_learnability); the first one is the "
                             "reference of the report, e.g. --methods rl cbf cbf_adaptive cbf_learnability")
    parser.add_argument("--final_episodes", type=int, default=200,
                        help="episodes per category used by the final evaluation (only quoted in the report)")
    arguments = parser.parse_args()
    results_dir = arguments.results_dir or results_directory_for(
        os.path.join(arguments.runs_dir, f"dim{arguments.space_dim}"))
    if not make_all_plots(arguments.runs_dir, arguments.space_dim, results_dir, method_names=arguments.methods,
                          final_episodes=arguments.final_episodes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
