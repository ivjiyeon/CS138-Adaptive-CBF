"""Diagnose whether the task pool and the curriculum signal can produce a useful curriculum.

Three questions, answered with numbers (written to results/diagnosis/task_pool_diagnosis.md):

  A. POOL   Are the categories solvable, and do they need anything a trivial controller cannot do?
            (feasibility ceiling, path tortuosity, 'drive straight + CBF filter' baseline, no learning)
  B. SIGNAL Does the adaptive curriculum's difficulty score separate the categories, and does it
            rank them like the real failures do? Is its learning-progress term mostly noise?
  C. EFFECT Is the realized category mix really different from uniform, and what is the smallest
            difference the number of seeds can detect?

Usage (NumPy / SciPy / pandas / gymnasium only, no PyTorch needed):
    python -m src.diagnostics.diagnose_task_pool --layouts 200 --runs_dir runs/experiments/dim2 \
        --methods cbf cbf_adaptive --output results/diagnosis/task_pool_diagnosis.md
"""
import argparse
import glob
import os
from collections import deque

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig
from src.curricula.curriculum import Curriculum
from src.env import CBFNavEnv
from src.diagnostics.pool_analysis import summarize_category

TRAIN_CATEGORY_NAMES = [category.name for category in TRAIN_CATEGORIES]


def parse_arguments():
    """Parse command-line options.

    Args:
        None (reads sys.argv).

    Returns:
        argparse.Namespace with layouts, runs_dir, methods, output, base_seed, skip_reactive.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layouts", type=int, default=200, help="random layouts per category for section A")
    parser.add_argument("--runs_dir", default="runs/experiments/dim2",
                        help="folder with <method>/seed*/final_evaluation.csv and metrics.csv")
    parser.add_argument("--methods", nargs="+", default=["cbf", "cbf_learnability"],
                        help="first = uniform-sampling reference, second = adaptive curriculum")
    parser.add_argument("--output", default="results/diagnosis/task_pool_diagnosis.md")
    parser.add_argument("--base_seed", type=int, default=10_000,
                        help="first layout seed; 10000 equals evaluate.run_episodes, so the layouts are the "
                             "SAME ones the learned policies were evaluated on")
    parser.add_argument("--skip_reactive", action="store_true", help="geometry only (much faster)")
    return parser.parse_args()


def markdown_table(dataframe, float_format="{:.2f}"):
    """Render a DataFrame as a GitHub-flavoured markdown table.

    Args:
        dataframe: pd.DataFrame. Index becomes the first column.
        float_format: str. Format string applied to float cells.

    Returns:
        str. The markdown table.
    """
    header = "| " + " | ".join([dataframe.index.name or ""] + [str(column) for column in dataframe.columns]) + " |"
    separator = "|" + "---|" * (len(dataframe.columns) + 1)
    lines = [header, separator]
    for index_value, row in dataframe.iterrows():
        cells = [float_format.format(value) if isinstance(value, (float, np.floating)) else str(value)
                 for value in row]
        lines.append("| " + " | ".join([str(index_value)] + cells) + " |")
    return "\n".join(lines)


def load_final_evaluations(runs_dir, method, filter_state):
    """Load final_evaluation.csv of every seed of one method.

    Args:
        runs_dir: str. Folder containing <method>/seed*/final_evaluation.csv.
        method: str. Method folder name, for example "cbf_adaptive".
        filter_state: str. "off" (raw policy action executed) or "on" (CBF filter executed too).

    Returns:
        list[pd.DataFrame], one per seed, indexed by category name, restricted to the chosen filter state.
    """
    evaluations = []
    for csv_path in sorted(glob.glob(os.path.join(runs_dir, method, "seed*", "final_evaluation.csv"))):
        table = pd.read_csv(csv_path)
        evaluations.append(table[table["filter"] == filter_state].set_index("category"))
    return evaluations


def compute_curriculum_difficulty_score(evaluation_row, metric_weights=(1.0, 0.5, 0.5),
                                        metric_scales=(1.0, 0.1, 0.2)):
    """Re-compute the safety part of the adaptive curriculum's difficulty score (src/curricula/curriculum.py, Eq. 10).

    Args:
        evaluation_row: pd.Series with violation_rate, violation_magnitude, intervention_magnitude.
        metric_weights: tuple of 3 floats. Same defaults as Curriculum.
        metric_scales: tuple of 3 floats. Same defaults as Curriculum.

    Returns:
        float. sum_k weight_k * clip(metric_k / scale_k, 0, 1); lies in [0, 2].
    """
    metrics = np.array([evaluation_row["violation_rate"], evaluation_row["violation_magnitude"],
                        evaluation_row["intervention_magnitude"]], dtype=float)
    return float((np.clip(metrics / np.array(metric_scales), 0.0, 1.0) * np.array(metric_weights)).sum())


def simulate_progress_term_noise(true_success_rate=0.65, window_size=20, episodes_per_update=6,
                                 success_smoothing=0.3, num_updates=2000, seed=0):
    """Measure the learning-progress term when the true success rate never changes (pure noise).

    Mimics CategoryStatistics (sliding window) + Curriculum.update (EMA, |delta| / 0.05 clipped to 1).

    Args:
        true_success_rate: float. Constant per-episode success probability of the simulated category.
        window_size: int. Episodes kept per category (CategoryStatistics.window_size).
        episodes_per_update: int. New finished episodes of this category per PPO update
            (about rollout_steps / episode_length / num_categories = 4096 / 120 / 5).
        success_smoothing: float. EMA factor of Curriculum.success_smoothing.
        num_updates: int. Number of simulated PPO updates.
        seed: int. Random seed.

    Returns:
        np.ndarray, shape (num_updates - 1,). Value of the progress term after every update.
    """
    random_generator = np.random.default_rng(seed)
    window = deque(maxlen=window_size)
    success_ema = None
    progress_values = []
    for _update in range(num_updates):
        for _episode in range(episodes_per_update):
            window.append(float(random_generator.random() < true_success_rate))
        current_success = float(np.mean(window))
        new_ema = current_success if success_ema is None else (
            (1 - success_smoothing) * success_ema + success_smoothing * current_success)
        if success_ema is not None:
            progress_values.append(min(abs(new_ema - success_ema) / 0.05, 1.0))
        success_ema = new_ema
    return np.array(progress_values)


def section_pool(arguments, report_lines):
    """Section A: feasibility ceiling, tortuosity and the learning-free reactive baseline per category.

    Args:
        arguments: argparse.Namespace from parse_arguments().
        report_lines: list[str]. Markdown lines; this function appends to it.

    Returns:
        pd.DataFrame indexed by category name with the columns of summarize_category.
    """
    environment = CBFNavEnv(EnvConfig(apply_filter=True))
    rows = []
    for category_index in range(len(ALL_CATEGORIES)):
        rows.append(summarize_category(environment, category_index, arguments.layouts,
                                       base_seed=arguments.base_seed,
                                       run_reactive=not arguments.skip_reactive))
        print(f"  pool analysis: {rows[-1]['category']} done", flush=True)
    pool_table = pd.DataFrame(rows).set_index("category")
    pool_table.index.name = "category"
    report_lines += ["## A. Task pool (policy-independent)", "",
                     "`feasible_rate` is the ceiling of ANY policy. `tortuosity` is shortest safe path / straight "
                     "distance (1.0 = no detour needed). `reactive_*` is the learning-free controller "
                     "'drive straight to the goal, CBF filter on'.", "", markdown_table(pool_table), ""]
    return pool_table


def section_headroom(pool_table, arguments, report_lines):
    """Section A2: compare learned policies (filter on) against the reactive baseline and the ceiling.

    Args:
        pool_table: pd.DataFrame from section_pool (needs reactive_safe_success when not skipped).
        arguments: argparse.Namespace from parse_arguments().
        report_lines: list[str]. Markdown lines; this function appends to it.

    Returns:
        None.
    """
    if "reactive_safe_success" not in pool_table.columns:
        return
    comparison = pd.DataFrame({"feasible_ceiling": pool_table["feasible_rate"],
                               "reactive_baseline": pool_table["reactive_safe_success"]})
    for method in arguments.methods:
        evaluations = load_final_evaluations(arguments.runs_dir, method, "on")
        if evaluations:
            comparison[f"{method} (filter on)"] = pd.concat(
                [evaluation["safe_success"] for evaluation in evaluations], axis=1).mean(axis=1)
    comparison.index.name = "category"
    report_lines += ["### Headroom: learned policy vs. learning-free baseline vs. ceiling (safe success)", "",
                     markdown_table(comparison), "",
                     "If the learned columns are not clearly above `reactive_baseline`, the pool contains "
                     "little that must be LEARNED, so no sampling order over it can improve the result.", ""]


def section_signal(arguments, report_lines):
    """Section B: does the adaptive curriculum's difficulty score carry usable information?

    Args:
        arguments: argparse.Namespace from parse_arguments().
        report_lines: list[str]. Markdown lines; this function appends to it.

    Returns:
        None.
    """
    report_lines += ["## B. Curriculum signal", ""]
    score_rows, failure_rows = [], []
    for method in arguments.methods:
        for seed_index, evaluation in enumerate(load_final_evaluations(arguments.runs_dir, method, "off")):
            for category_name in TRAIN_CATEGORY_NAMES:
                row = evaluation.loc[category_name]
                score_rows.append({"method": method, "seed": seed_index, "category": category_name,
                                   "difficulty_score": compute_curriculum_difficulty_score(row),
                                   "failure_rate": 1.0 - row["safe_success"],
                                   "timeout_rate": row["timeout_rate"], "collision_rate": row["collision_rate"]})
    if not score_rows:
        report_lines += ["(no final_evaluation.csv files found; section skipped)", ""]
        return
    score_table = pd.DataFrame(score_rows)
    per_category = score_table.groupby(["method", "category"])[
        ["difficulty_score", "failure_rate", "timeout_rate", "collision_rate"]].mean()
    report_lines += ["Mean curriculum difficulty score vs. real failure (filter off, per method and category):", "",
                     markdown_table(per_category.reset_index().set_index("method")), ""]
    for method in arguments.methods:
        subset = score_table[score_table["method"] == method].groupby("category")[
            ["difficulty_score", "failure_rate", "timeout_rate"]].mean()
        spread = subset["difficulty_score"].max() - subset["difficulty_score"].min()
        implied_probabilities = np.exp(subset["difficulty_score"]) / np.exp(subset["difficulty_score"]).sum()
        report_lines.append(
            f"- `{method}`: score spread across categories = {spread:.3f}; softmax(beta=1) of the scores alone gives "
            f"probabilities {implied_probabilities.min():.3f} .. {implied_probabilities.max():.3f} (uniform = 0.200); "
            f"Spearman(score, failure) = {stats.spearmanr(subset['difficulty_score'], subset['failure_rate'])[0]:.2f}, "
            f"Spearman(score, timeout) = {stats.spearmanr(subset['difficulty_score'], subset['timeout_rate'])[0]:.2f}")
    progress_noise = simulate_progress_term_noise()
    report_lines += ["",
                     f"Learning-progress term when the TRUE success rate is constant: mean {progress_noise.mean():.2f}, "
                     f"P(term > 0.5) = {(progress_noise > 0.5).mean():.2f}. Compare with the safety score of "
                     f"{score_table['difficulty_score'].mean():.2f}: the progress term is mostly sampling noise and "
                     f"dominates the score.", ""]
    floor_mass = Curriculum(len(TRAIN_CATEGORIES)).floor * len(TRAIN_CATEGORIES)
    report_lines += [f"The hard probability floor reserves {floor_mass:.0%} of all episodes for uniform sampling "
                     f"(floor 0.10 x 5 categories).", ""]


def section_effect(arguments, report_lines):
    """Section C: realized category mix vs. uniform, and statistical power of the comparison.

    Args:
        arguments: argparse.Namespace from parse_arguments().
        report_lines: list[str]. Markdown lines; this function appends to it.

    Returns:
        None.
    """
    adaptive_method = arguments.methods[-1]
    mixes = []
    for metrics_path in sorted(glob.glob(os.path.join(arguments.runs_dir, adaptive_method, "seed*", "metrics.csv"))):
        metrics = pd.read_csv(metrics_path)
        probability_columns = [f"sampling_prob_{name}" for name in TRAIN_CATEGORY_NAMES]
        if all(column in metrics.columns for column in probability_columns):
            mixes.append(metrics[probability_columns].mean().values)
    report_lines += ["## C. Effect size", ""]
    if mixes:
        mean_mix = np.mean(mixes, axis=0)
        total_variation = 0.5 * np.abs(mean_mix - 1.0 / len(mean_mix)).sum()
        report_lines += [
            f"Average realized sampling mix of `{adaptive_method}` over training: "
            + ", ".join(f"{name} {share:.0%}" for name, share in zip(TRAIN_CATEGORY_NAMES, mean_mix))
            + f" (total-variation distance to uniform = {total_variation:.3f}).", ""]
    for category_group, group_names in (("trained-on", TRAIN_CATEGORY_NAMES),
                                        ("held-out", [category.name for category in ALL_CATEGORIES
                                                      if category.name not in TRAIN_CATEGORY_NAMES])):
        per_method = {}
        for method in arguments.methods:
            per_method[method] = np.array([evaluation.loc[group_names, "safe_success"].mean()
                                           for evaluation in load_final_evaluations(arguments.runs_dir, method, "off")])
        if all(len(values) > 1 for values in per_method.values()) and len(per_method) >= 2:
            reference, challenger = per_method[arguments.methods[0]], per_method[arguments.methods[-1]]
            pooled_std = np.sqrt((reference.var(ddof=1) + challenger.var(ddof=1)) / 2)
            minimum_detectable_effect = 2.8 * pooled_std * np.sqrt(2 / len(reference))
            p_value = stats.ttest_ind(reference, challenger, equal_var=False)[1]
            report_lines.append(
                f"- {category_group}: {arguments.methods[0]} {reference.mean():.3f} vs {arguments.methods[-1]} "
                f"{challenger.mean():.3f} (Welch p = {p_value:.2f}); with {len(reference)} seeds the smallest effect "
                f"detectable at 80% power is about {minimum_detectable_effect:.3f} safe-success points.")
    report_lines.append("")


def main():
    """Run sections A-C and write the markdown report.

    Args:
        None (options come from parse_arguments()).

    Returns:
        None. Writes arguments.output and prints it.
    """
    arguments = parse_arguments()
    report_lines = ["# Task-pool and curriculum-signal diagnosis", ""]
    pool_table = section_pool(arguments, report_lines)
    section_headroom(pool_table, arguments, report_lines)
    section_signal(arguments, report_lines)
    section_effect(arguments, report_lines)
    os.makedirs(os.path.dirname(arguments.output) or ".", exist_ok=True)
    with open(arguments.output, "w") as report_file:
        report_file.write("\n".join(report_lines))
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
