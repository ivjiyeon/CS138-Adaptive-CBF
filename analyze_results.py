"""Comprehensive analysis of the AdaptiveCBF `runs/` folder (what `results/` is built from).

Usage (from the project root):
    python analyze_results.py --project_root . --output_dir results_analysis

Reads every final_evaluation.csv / metrics.csv / train_losses.csv below runs/ and the observation
normalizer stored in each model.pt (without needing PyTorch), then writes:
    tables/*.csv   summary tables (method x filter x split, per category, failure modes, t-tests, ...)
    *.png          four diagnostic figures
and prints the headline numbers to the console.
"""
import argparse
import glob
import os
import pickle
import re
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METHOD_ORDER = ["rl", "cbf", "cbf_fixed", "cbf_adaptive", "cbf_adaptive_pref",
                "cbf_static", "cbf_filter_only", "cbf_reward_only", "cbf_adaptive_noimit"]
CATEGORY_ORDER = ["sparse", "medium", "dense", "narrow", "dense_noisy",
                  "heldout_dense", "heldout_narrow", "heldout_big"]
TRAIN_CATEGORY_NAMES = CATEGORY_ORDER[:5]


# ----------------------------------------------------------------------------- loading
def parse_run_directory(run_directory):
    """Extract experiment family, dimension, method and seed from a run folder path.

    Args:
        run_directory: str. Path such as ".../runs/experiments/dim2/cbf_adaptive/seed0".

    Returns:
        tuple (family: str, space_dim: int, method: str, seed: int).
    """
    match = re.search(r"runs/(experiments|protocol)/dim(\d)/([^/]+)/seed(\d+)", run_directory)
    family, space_dim, method, seed = match.groups()
    return family, int(space_dim), method, int(seed)


def load_all_runs(runs_root, csv_name):
    """Concatenate one CSV file type from every run into one tidy DataFrame.

    Args:
        runs_root: str. The runs/ folder.
        csv_name: str. File name inside each seed folder (e.g. "final_evaluation.csv").

    Returns:
        pd.DataFrame with the CSV columns plus family, space_dim, method and seed.
    """
    frames = []
    pattern = os.path.join(runs_root, "*", "dim*", "*", "seed*", csv_name)
    for csv_path in sorted(glob.glob(pattern)):
        frame = pd.read_csv(csv_path)
        family, space_dim, method, seed = parse_run_directory(os.path.dirname(csv_path))
        frame["family"], frame["space_dim"] = family, space_dim
        frame["method"], frame["seed"] = method, seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class _TorchFreeUnpickler(pickle.Unpickler):
    """Unpickler that replaces every torch object by a dummy so model.pt opens without PyTorch."""

    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    def find_class(self, module, name):
        return self._Dummy if module.startswith("torch") else super().find_class(module, name)

    def persistent_load(self, persistent_id):
        return self._Dummy()


def read_observation_normalizer(checkpoint_path):
    """Read the running observation statistics stored inside a model.pt file.

    Args:
        checkpoint_path: str. Path to a checkpoint written by PPOAgent.save().

    Returns:
        tuple (mean: np.ndarray, variance: np.ndarray, count: float).
    """
    with zipfile.ZipFile(checkpoint_path) as archive:
        pickle_name = [name for name in archive.namelist() if name.endswith("data.pkl")][0]
        with archive.open(pickle_name) as pickle_file:
            checkpoint = _TorchFreeUnpickler(pickle_file).load()
    mean, variance, count = checkpoint["normalizer"]
    return np.asarray(mean), np.asarray(variance), float(count)


# ----------------------------------------------------------------------------- tables
def add_failure_mode_columns(final_evaluation):
    """Add timeout_rate and unsafe_goal_rate columns to the final-evaluation table.

    timeout_rate = 1 - goal_rate - collision_rate  (episode ended by the 300-step limit)
    unsafe_goal_rate = goal_rate - safe_success    (goal reached but the d_min buffer was entered)

    Args:
        final_evaluation: pd.DataFrame from load_all_runs(..., "final_evaluation.csv").

    Returns:
        pd.DataFrame copy with the two extra columns.
    """
    table = final_evaluation.copy()
    table["timeout_rate"] = 1.0 - table["goal_rate"] - table["collision_rate"]
    table["unsafe_goal_rate"] = table["goal_rate"] - table["safe_success"]
    return table


def summarize_by_method(final_evaluation):
    """Macro-average over categories per seed, then mean/std over seeds.

    Args:
        final_evaluation: pd.DataFrame with failure-mode columns (see add_failure_mode_columns).

    Returns:
        pd.DataFrame indexed by (space_dim, filter, split, method) with mean and std columns.
    """
    metric_names = ["safe_success", "goal_rate", "collision_rate", "timeout_rate",
                    "unsafe_goal_rate", "violation_rate", "intervention_magnitude", "episode_return"]
    per_seed = (final_evaluation.groupby(["space_dim", "filter", "split", "method", "seed"])
                [metric_names].mean().reset_index())
    summary = per_seed.groupby(["space_dim", "filter", "split", "method"])[metric_names].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary.reset_index()


def run_significance_tests(final_evaluation):
    """Welch t-tests on per-seed macro-average safe success (only 3 seeds per method!).

    Args:
        final_evaluation: pd.DataFrame of the "experiments" family.

    Returns:
        pd.DataFrame with columns space_dim, filter, comparison, mean_difference, p_value.
    """
    per_seed = (final_evaluation.groupby(["space_dim", "filter", "method", "seed"])
                ["safe_success"].mean().reset_index())
    present = set(per_seed.method.unique())
    comparisons = [(method, "rl") for method in METHOD_ORDER[1:] if method in present and "rl" in present]
    comparisons += [(method, "cbf") for method in ("cbf_fixed", "cbf_adaptive", "cbf_adaptive_pref",
                                                   "cbf_static") if method in present and "cbf" in present]
    comparisons += [("cbf_adaptive", "cbf_static")] if {"cbf_adaptive", "cbf_static"} <= present else []
    random_generator = np.random.default_rng(0)
    rows = []
    for space_dim in (2, 3):
        for filter_state in ("off", "on"):
            subset = per_seed[(per_seed.space_dim == space_dim) & (per_seed["filter"] == filter_state)]
            for method, reference in comparisons:
                method_scores = subset[subset.method == method].safe_success.values
                reference_scores = subset[subset.method == reference].safe_success.values
                _statistic, p_value = stats.ttest_ind(method_scores, reference_scores, equal_var=False)
                bootstrap_differences = [
                    random_generator.choice(method_scores, len(method_scores)).mean()
                    - random_generator.choice(reference_scores, len(reference_scores)).mean()
                    for _ in range(5000)]
                rows.append({"space_dim": space_dim, "filter": filter_state,
                             "comparison": f"{method} vs {reference}",
                             "num_seeds": len(method_scores),
                             "mean_difference": method_scores.mean() - reference_scores.mean(),
                             "ci95_low": np.percentile(bootstrap_differences, 2.5),
                             "ci95_high": np.percentile(bootstrap_differences, 97.5),
                             "p_value": p_value})
    return pd.DataFrame(rows)


def fixed_curriculum_sampling_share(num_categories=5, resolution=100_000):
    """Fraction of training episodes each category receives under the ORIGINAL 'fixed' schedule.

    Mirrors the old Curriculum.sample(): at progress p, the first 1 + int(p * N) categories are
    unlocked and sampled uniformly (the new schedule is Curriculum.fixed_mix_over_training()).

    Args:
        num_categories: int. Number of training categories N.
        resolution: int. Number of progress points used for the numerical integral.

    Returns:
        np.ndarray, shape (num_categories,), sums to 1.
    """
    share = np.zeros(num_categories)
    for progress in np.linspace(0.0, 1.0, resolution, endpoint=False):
        num_unlocked = min(num_categories, 1 + int(progress * num_categories))
        share[:num_unlocked] += 1.0 / num_unlocked
    return share / resolution


def measured_adaptive_sampling_share(training_metrics, method, space_dim):
    """Mean logged sampling probability of each training category for an adaptive method.

    Args:
        training_metrics: pd.DataFrame from load_all_runs(..., "metrics.csv").
        method: str. "cbf_adaptive" or "cbf_adaptive_pref".
        space_dim: int. 2 or 3.

    Returns:
        np.ndarray, shape (5,), average sampling probability per training category.
    """
    subset = training_metrics[(training_metrics.method == method)
                              & (training_metrics.space_dim == space_dim)
                              & (training_metrics.family == "experiments")]
    return np.array([subset[f"sampling_prob_{name}"].mean() for name in TRAIN_CATEGORY_NAMES])


# ----------------------------------------------------------------------------- figures
def plot_failure_modes(final_evaluation, output_path):
    """Stacked bars: safe success / unsafe goal / collision / timeout per method.

    Args:
        final_evaluation: pd.DataFrame (experiments family) with failure-mode columns.
        output_path: str. PNG path.

    Returns:
        None. Writes the figure.
    """
    outcome_columns = [("safe_success", "safe success", "#2e7d32"),
                       ("unsafe_goal_rate", "goal but entered d_min buffer", "#9ccc65"),
                       ("collision_rate", "collision", "#c62828"),
                       ("timeout_rate", "timeout (stuck / dithering)", "#9e9e9e")]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
    for row_index, filter_state in enumerate(("off", "on")):
        for column_index, space_dim in enumerate((2, 3)):
            axis = axes[row_index, column_index]
            subset = final_evaluation[(final_evaluation["filter"] == filter_state)
                                      & (final_evaluation.space_dim == space_dim)]
            means = (subset.groupby("method")[[c[0] for c in outcome_columns]].mean()
                     .reindex(METHOD_ORDER).dropna(how="all"))
            bottom = np.zeros(len(means))
            for column_name, label, color in outcome_columns:
                axis.bar(means.index, means[column_name], bottom=bottom, label=label, color=color)
                bottom += means[column_name].values
            axis.set_title(f"{space_dim}D, CBF filter {filter_state.upper()} (mean over 8 categories, 3 seeds)")
            axis.tick_params(axis="x", rotation=20)
            axis.set_ylabel("share of episodes")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    figure.suptitle("Where do episodes end? With the filter ON, almost every failure is a timeout, not a collision")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_delta_versus_rl(final_evaluation, output_path):
    """Heatmaps of per-category safe-success difference (method minus plain RL).

    Args:
        final_evaluation: pd.DataFrame (experiments family).
        output_path: str. PNG path.

    Returns:
        None. Writes the figure.
    """
    figure, axes = plt.subplots(2, 2, figsize=(14, 7.5))
    for row_index, filter_state in enumerate(("off", "on")):
        for column_index, space_dim in enumerate((2, 3)):
            axis = axes[row_index, column_index]
            subset = final_evaluation[(final_evaluation["filter"] == filter_state)
                                      & (final_evaluation.space_dim == space_dim)]
            table = (subset.pivot_table(index="method", columns="category", values="safe_success",
                                        aggfunc="mean").reindex(METHOD_ORDER).dropna(how="all")[CATEGORY_ORDER])
            delta = table.subtract(table.loc["rl"], axis=1).drop(index="rl")
            image = axis.imshow(delta.values, cmap="RdYlGn", vmin=-0.5, vmax=0.5, aspect="auto")
            axis.set_xticks(range(len(CATEGORY_ORDER)))
            axis.set_xticklabels(CATEGORY_ORDER, rotation=30, ha="right", fontsize=8)
            axis.set_yticks(range(len(delta)))
            axis.set_yticklabels(delta.index, fontsize=8)
            for y_index in range(delta.shape[0]):
                for x_index in range(delta.shape[1]):
                    axis.text(x_index, y_index, f"{delta.values[y_index, x_index]:+.2f}",
                              ha="center", va="center", fontsize=7)
            axis.set_title(f"{space_dim}D, filter {filter_state.upper()}: safe success minus plain RL")
    figure.colorbar(image, ax=axes, shrink=0.8, label="difference in safe success")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_curriculum_sampling_share(training_metrics, output_path):
    """Compare the share of training episodes per category under each curriculum.

    Args:
        training_metrics: pd.DataFrame from load_all_runs(..., "metrics.csv").
        output_path: str. PNG path.

    Returns:
        None. Writes the figure.
    """
    shares = {"uniform / rl / cbf": np.full(5, 0.2),
              "fixed (analytic)": fixed_curriculum_sampling_share(),
              "adaptive 2D": measured_adaptive_sampling_share(training_metrics, "cbf_adaptive", 2),
              "adaptive 3D": measured_adaptive_sampling_share(training_metrics, "cbf_adaptive", 3),
              "adaptive+pref 2D": measured_adaptive_sampling_share(training_metrics, "cbf_adaptive_pref", 2),
              "adaptive+pref 3D": measured_adaptive_sampling_share(training_metrics, "cbf_adaptive_pref", 3)}
    figure, axis = plt.subplots(figsize=(11, 4.5))
    bar_width = 0.8 / len(shares)
    for offset_index, (label, share) in enumerate(shares.items()):
        axis.bar(np.arange(5) + offset_index * bar_width, share, bar_width, label=label)
    axis.set_xticks(np.arange(5) + 0.4 - bar_width / 2)
    axis.set_xticklabels(TRAIN_CATEGORY_NAMES)
    axis.set_ylabel("share of training episodes")
    axis.set_title("Effective training mix: adaptive starves sparse/medium; fixed starves narrow/dense_noisy")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_normalizer_artifact(runs_root, final_evaluation, output_path):
    """Show that the sparse-only policy never saw variance in obstacle slots 3-5.

    Left: per-feature normalizer variance of the 2D sparse_only policy versus the fixed curriculum
    policy (log scale). Right: safe success of the sparse_only policy versus plain RL on each
    category, filter OFF, for 2D and 3D.

    Args:
        runs_root: str. The runs/ folder (model.pt files are read).
        final_evaluation: pd.DataFrame with both protocol and experiments rows.
        output_path: str. PNG path.

    Returns:
        None. Writes the figure.
    """
    figure, (variance_axis, success_axis) = plt.subplots(1, 2, figsize=(14, 4.8))
    for label, relative_path in (("sparse_only", "protocol/dim2/sparse_only/seed0/model.pt"),
                                 ("curriculum (fixed)", "protocol/dim2/curriculum/seed0/model.pt")):
        _mean, variance, _count = read_observation_normalizer(os.path.join(runs_root, relative_path))
        variance_axis.semilogy(np.maximum(variance, 1e-12), marker="o", label=label)
    variance_axis.axhline(1e-8, color="red", linestyle="--", label="epsilon inside the normalizer (1e-8)")
    variance_axis.set_xlabel("observation index (0-1 goal; then 4 features x 5 obstacle slots)")
    variance_axis.set_ylabel("running variance (log scale)")
    variance_axis.set_title("Obstacle slots 3-5: variance ~2e-10 -> inputs amplified ~10,000x")
    variance_axis.legend(fontsize=8)

    off_runs = final_evaluation[final_evaluation["filter"] == "off"]
    width = 0.2
    series = [("sparse_only 2D", "protocol", "sparse_only", 2), ("rl 2D", "experiments", "rl", 2),
              ("sparse_only 3D", "protocol", "sparse_only", 3), ("rl 3D", "experiments", "rl", 3)]
    for series_index, (label, family, method, space_dim) in enumerate(series):
        subset = off_runs[(off_runs.family == family) & (off_runs.method == method)
                          & (off_runs.space_dim == space_dim)]
        values = subset.groupby("category").safe_success.mean().reindex(CATEGORY_ORDER)
        success_axis.bar(np.arange(8) + series_index * width, values, width, label=label)
    success_axis.set_xticks(np.arange(8) + 1.5 * width)
    success_axis.set_xticklabels(CATEGORY_ORDER, rotation=30, ha="right", fontsize=8)
    success_axis.set_ylabel("safe success (filter OFF)")
    success_axis.set_title("Sparse-only collapses to ~0 even where plain RL gets 0.8+ (3D medium)")
    success_axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ----------------------------------------------------------------------------- main
def main():
    """Command-line entry point: load all runs, write tables and figures, print headline numbers.

    Args:
        None (reads --project_root and --output_dir from the command line).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".", help="folder that contains runs/")
    parser.add_argument("--output_dir", default="results_analysis")
    arguments = parser.parse_args()

    runs_root = os.path.join(arguments.project_root, "runs")
    tables_directory = os.path.join(arguments.output_dir, "tables")
    os.makedirs(tables_directory, exist_ok=True)

    final_evaluation = add_failure_mode_columns(load_all_runs(runs_root, "final_evaluation.csv"))
    training_metrics = load_all_runs(runs_root, "metrics.csv")
    experiments_only = final_evaluation[final_evaluation.family == "experiments"]

    summarize_by_method(experiments_only).to_csv(os.path.join(tables_directory, "method_summary.csv"), index=False)
    (experiments_only.pivot_table(index=["space_dim", "filter", "method"], columns="category",
                                  values="safe_success", aggfunc="mean")[CATEGORY_ORDER]
     .to_csv(os.path.join(tables_directory, "per_category_safe_success.csv")))
    significance = run_significance_tests(experiments_only)
    significance.to_csv(os.path.join(tables_directory, "significance_tests.csv"), index=False)

    plot_failure_modes(experiments_only, os.path.join(arguments.output_dir, "failure_modes.png"))
    plot_delta_versus_rl(experiments_only, os.path.join(arguments.output_dir, "delta_vs_rl.png"))
    plot_curriculum_sampling_share(training_metrics, os.path.join(arguments.output_dir, "curriculum_sampling_share.png"))
    try:  # only meaningful for runs trained BEFORE the normalizer fix (variance ~1e-10 in padded slots)
        plot_normalizer_artifact(runs_root, final_evaluation,
                                 os.path.join(arguments.output_dir, "sparse_only_normalizer_artifact.png"))
    except (KeyError, IndexError, FileNotFoundError) as error:
        print("skipped normalizer-artifact figure:", error)

    print("fixed-curriculum sampling share:", dict(zip(TRAIN_CATEGORY_NAMES,
                                                       fixed_curriculum_sampling_share().round(3))))
    print(significance.round(3).to_string(index=False))
    print(f"outputs written to {arguments.output_dir}")


if __name__ == "__main__":
    main()
