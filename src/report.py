"""Method-comparison report: filter-off and filter-on results side by side, with paired tests.

Called by src/plotting.make_all_plots (python -m src.plotting / analyze_runs.sh). Writes
    comparison_report.md    tables for a write-up
    comparison_long.csv     every number of the report in long format (for your own plots)

What is compared, and why these baselines are the fair ones for the adaptive curriculum:
    rl              plain PPO, uniform sampling, no filter in training (is CBF-RL needed at all?)
    cbf             CBF-RL, uniform sampling (is ANY curriculum needed?)
    cbf_fixed       CBF-RL, hand-designed easy-to-hard schedule
    cbf_mix_static  CBF-RL sampling categories with the overall mix the adaptive run of the same
                    seed ended up using (is the benefit just "more dense_noisy episodes"?)
    cbf_mix_replay  CBF-RL replaying the adaptive run's probability schedule over time, without
                    feedback from its own policy (is the benefit the timing, or the adaptivity?)
Only if adaptive beats BOTH mix controls can the gain be attributed to adaptivity rather than to
category frequency.

All numbers come from final_evaluation.csv (one value per seed = mean over its evaluation
episodes). Intervals are 95% percentile-bootstrap intervals over seeds; differences are paired
by seed (seedK of method A vs seedK of method B). '*' marks differences whose interval excludes 0.
"""
import csv
import os

import numpy as np

from src.config import ALL_CATEGORIES
from src.plotting import final_group_mean, method_label
from src.stats import bootstrap_mean_ci, format_ci, format_difference, paired_bootstrap_difference

HEADLINE_METRICS = (("safe_success", "Safe success (higher is better)"),
                    ("collision_rate", "Collision rate (lower is better)"),
                    ("timeout_rate", "Timeout rate (lower is better)"),
                    ("goal_rate", "Goal rate, any safety outcome"),
                    ("spl", "SPL: success weighted by path length (higher is better)"),
                    ("path_efficiency", "Path efficiency of successful episodes (conditional on success)"),
                    ("violation_rate", "CBF violation rate of the raw action (lower is better)"))
COMPARISON_METRICS = ("safe_success", "collision_rate", "timeout_rate", "spl")
BASELINE_METHODS = ("rl", "cbf", "cbf_fixed", "cbf_mix_static", "cbf_mix_replay")
ADAPTIVE_METHODS = ("cbf_adaptive", "cbf_adaptive_pref")
GROUPS = (("seen", "off"), ("seen", "on"), ("heldout", "off"), ("heldout", "on"))


def per_seed_group_values(run_list, split, filter_state, metric_name):
    """Args:
        run_list: list of run dicts (discover_runs) of one method.
        split: "seen" or "heldout".
        filter_state: "off" or "on".
        metric_name: str.

    Returns:
        dict seed name -> value averaged over the split's categories (runs without
        final_evaluation.csv or without the metric are skipped).
    """
    values = {}
    for run in run_list:
        if run["final_rows"] and metric_name in run["final_rows"][0]:
            values[run["seed"]] = final_group_mean(run["final_rows"], split, filter_state, metric_name)
    return values


def per_seed_category_values(run_list, category_name, filter_state, metric_name):
    """Args:
        run_list, filter_state, metric_name: see per_seed_group_values.
        category_name: str.

    Returns:
        dict seed name -> value of that single category.
    """
    values = {}
    for run in run_list:
        for row in run["final_rows"] or []:
            if row["category"] == category_name and row["filter"] == filter_state and metric_name in row:
                values[run["seed"]] = row[metric_name]
    return values


def markdown_table(header, body_rows):
    """Args:
        header: list[str].
        body_rows: list[list[str]].

    Returns:
        list[str]. Markdown lines.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return lines + ["| " + " | ".join(cells) + " |" for cells in body_rows]


def write_comparison_report(runs_by_method, space_dim, results_dir):
    """Write comparison_report.md and comparison_long.csv.

    Args:
        runs_by_method: output of src.plotting.discover_runs.
        space_dim: int. Used in the title.
        results_dir: str. Output folder.

    Returns:
        list[str]. Paths written (empty if no run has a final_evaluation.csv).
    """
    methods = {name: runs for name, runs in runs_by_method.items() if any(run["final_rows"] for run in runs)}
    if not methods:
        print("No final_evaluation.csv found; skipping comparison report.")
        return []
    os.makedirs(results_dir, exist_ok=True)
    long_rows = []
    seeds_per_method = {name: sum(1 for run in runs if run["final_rows"]) for name, runs in methods.items()}
    lines = [f"# Method comparison ({space_dim}D)", "",
             "Seeds with a final evaluation: " + ", ".join(f"`{name}`={count}" for name, count in seeds_per_method.items()),
             "",
             "Cells: mean over seeds [95% bootstrap CI]. **off** = raw policy action executed (what the policy "
             "learned); **on** = CBF filter (and nominal escape) executed at test time. 'seen' = categories the "
             "method trained on, 'heldout' = never trained on. Safe success + collision + timeout do not "
             "sum to 1 (an episode can reach the goal after entering the unsafe set); goal + collision + "
             "timeout do.", ""]
    if min(seeds_per_method.values()) < 5:
        lines += ["> Fewer than 5 seeds for some methods: bootstrap intervals are unreliable. "
                  "Use 10 seeds (run_experiments.sbatch default).", ""]

    # ---------------------------------------------------------------- 1. headline tables
    lines += ["## 1. Headline metrics, filter off and on", ""]
    for metric_name, metric_title in HEADLINE_METRICS:
        body = []
        for method_name, run_list in methods.items():
            cells = [method_label(method_name)]
            for split, filter_state in GROUPS:
                values = list(per_seed_group_values(run_list, split, filter_state, metric_name).values())
                mean_value, low, high = bootstrap_mean_ci(values)
                cells.append(format_ci(mean_value, low, high))
                long_rows.append({"table": "group", "method": method_name, "group": split, "filter": filter_state,
                                  "metric": metric_name, "mean": mean_value, "ci_low": low, "ci_high": high,
                                  "num_seeds": int(np.sum(~np.isnan(np.asarray(values, dtype=float))))})
            body.append(cells)
        lines += [f"### {metric_title}", ""]
        lines += markdown_table(["method", "seen, off", "seen, on", "heldout, off", "heldout, on"], body)
        lines.append("")

    # ---------------------------------------------------------------- 2. paired differences
    adaptive_present = [name for name in ADAPTIVE_METHODS if name in methods]
    baselines_present = [name for name in BASELINE_METHODS if name in methods]
    missing_controls = [name for name in ("cbf", "cbf_mix_static", "cbf_mix_replay", "rl") if name not in methods]
    lines += ["## 2. Adaptive curriculum minus each baseline (paired by seed)", ""]
    if missing_controls:
        lines += [f"> Missing baselines: {', '.join(missing_controls)}. Without the two mix-matched controls a "
                  "difference to `cbf` can come from category frequency alone (run_controls.sbatch).", ""]
    for adaptive_name in adaptive_present:
        for metric_name in COMPARISON_METRICS:
            body = []
            for baseline_name in baselines_present:
                cells = [method_label(baseline_name)]
                for split, filter_state in GROUPS:
                    baseline_values = per_seed_group_values(methods[baseline_name], split, filter_state, metric_name)
                    adaptive_values = per_seed_group_values(methods[adaptive_name], split, filter_state, metric_name)
                    difference, low, high, num_pairs = paired_bootstrap_difference(baseline_values, adaptive_values)
                    cells.append(format_difference(difference, low, high) + (f" (n={num_pairs})" if num_pairs else ""))
                    long_rows.append({"table": "paired_difference", "method": f"{adaptive_name} - {baseline_name}",
                                      "group": split, "filter": filter_state, "metric": metric_name,
                                      "mean": difference, "ci_low": low, "ci_high": high, "num_seeds": num_pairs})
                body.append(cells)
            lines += [f"### `{adaptive_name}` minus baseline: {metric_name}", ""]
            lines += markdown_table(["baseline", "seen, off", "seen, on", "heldout, off", "heldout, on"], body)
            lines.append("")
        # Note: 'seen' of rl / cbf / cbf_fixed / mix controls is the same 5 categories as for adaptive.
    if not adaptive_present:
        lines += ["_No adaptive runs found._", ""]

    # ---------------------------------------------------------------- 3. per category
    lines += ["## 3. Safe success and timeout per category", ""]
    category_names = [category.name for category in ALL_CATEGORIES]
    for metric_name in ("safe_success", "timeout_rate", "collision_rate"):
        for filter_state in ("off", "on"):
            body = []
            for method_name, run_list in methods.items():
                cells = [method_label(method_name)]
                for category_name in category_names:
                    values = list(per_seed_category_values(run_list, category_name, filter_state, metric_name).values())
                    mean_value, low, high = bootstrap_mean_ci(values)
                    cells.append(format_ci(mean_value, low, high))
                    long_rows.append({"table": "category", "method": method_name, "group": category_name,
                                      "filter": filter_state, "metric": metric_name, "mean": mean_value,
                                      "ci_low": low, "ci_high": high,
                                      "num_seeds": int(np.sum(~np.isnan(np.asarray(values, dtype=float))))})
                body.append(cells)
            lines += [f"### {metric_name}, filter {filter_state}", ""]
            lines += markdown_table(["method"] + category_names, body)
            lines.append("")

    lines += ["## Reading guide", "",
              "- Claim 'adaptive helps' only where its difference to `cbf`, `cbf_mix_static` AND `cbf_mix_replay` "
              "is positive with an interval excluding 0 (marked *).",
              "- A higher filter-on safe success together with a higher timeout rate means the filter is "
              "freezing the robot, not that the policy is safer; look at both.",
              "- `rl` never had the filter during training, so its filter-on row measures a test-time filter "
              "bolted onto an unaware policy.",
              "- Path efficiency is conditional on success: compare SPL for an unbiased efficiency number."]

    report_path = os.path.join(results_dir, "comparison_report.md")
    with open(report_path, "w") as report_file:
        report_file.write("\n".join(lines) + "\n")
    csv_path = os.path.join(results_dir, "comparison_long.csv")
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    return [report_path, csv_path]
