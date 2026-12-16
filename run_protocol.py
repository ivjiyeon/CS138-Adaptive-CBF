"""The two-stage protocol of the project, end to end.

  Stage 1  Train a policy ONLY on the sparse environment ("sparse_only") and evaluate it on every
           category (sparse = what it was trained on, the others = transfer). Results are saved.
  Stage 2  Continue training THAT policy (warm start from the stage-1 checkpoint of the same seed) with the
           ADAPTIVE curriculum over all training categories ("curriculum"), evaluate it on every category and
           compare it with the stage-1 policy. (--stage2_curriculum fixed uses the hand-designed schedule.)

Both stages use the same safety mode and PPO settings. Stage 2 starts from the stage-1 weights and observation
statistics; its metrics.csv / train_losses.csv count steps from 0 again. NOTE: the stage-2 policy has had
stage1_steps + stage2_steps of training in total, the stage-1 policy only stage1_steps.

Usage:
    python run_protocol.py --mode all --seeds 3 --stage1_steps 1000000 --stage2_steps 1000000
    python run_protocol.py --mode train --policy sparse_only --seed 0     # stage 1 of one seed
    python run_protocol.py --mode train --policy curriculum  --seed 0     # stage 2 (needs stage 1 of the same seed)
    python run_protocol.py --mode report                                  # aggregate finished runs

Files written (the results folder mirrors the runs folder, see src/paths.py):
    runs/protocol/dim<D>/<sparse_only|curriculum>/seed<N>/   model.pt, metrics.csv, train_losses.csv, final_evaluation.csv
    results/protocol/dim<D>/protocol_report.md      tables for both stages
    results/protocol/dim<D>/protocol_summary.csv    the same numbers as CSV
    results/protocol/dim<D>/protocol_comparison.png bars per category, both stages
    results/protocol/dim<D>/<policy>/               policy-specific learning/loss plots
    (per-run evaluation and trajectory figures: analyze_runs.sh)
"""
import argparse
import csv
import os
import warnings

import numpy as np

from evaluate import evaluate_all_categories, save_result_rows_csv
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES
from src.env import CBFNavEnv
from src.paths import results_directory_for
from src.plotting import (make_all_plots, mean_of, metric_values, plot_protocol_comparison,
                          read_final_evaluation_csv, std_of)
from train import build_argument_parser, train

POLICY_NAMES = ("sparse_only", "curriculum")
STAGE_1_CATEGORY = "sparse"
COMPLEX_CATEGORIES = ("dense", "narrow", "dense_noisy", "heldout_dense", "heldout_narrow", "heldout_big")
REPORT_METRICS = (("safe_success", "safe success"), ("goal_rate", "goal rate"),
                  ("collision_rate", "collision"), ("timeout_rate", "timeout"),
                  ("violation_rate", "CBF viol. rate"),
                  ("path_efficiency", "path eff."))
SUMMARY_METRICS = ("safe_success", "goal_rate", "collision_rate", "timeout_rate", "violation_rate",
                   "violation_rate_near", "near_obstacle_share", "episode_violation_rate",
                   "violation_magnitude", "intervention_magnitude", "path_efficiency",
                   "episode_return", "value_loss", "cbf_penalty")


# ====================================================================== setup
def build_parser():
    """Create the command-line parser of this script.

    Args:
        None.

    Returns:
        argparse.ArgumentParser with the options described in the module docstring.
    """
    parser = argparse.ArgumentParser(description="Two-stage protocol: sparse-only, then adaptive curriculum on top")
    parser.add_argument("--mode", choices=["all", "train", "report"], default="all",
                        help="all = train every policy/seed then report; train = one policy/seed; "
                             "report = aggregate finished runs")
    parser.add_argument("--policy", choices=POLICY_NAMES, default=None,
                        help="for --mode train: sparse_only = stage 1, curriculum = stage 2")
    parser.add_argument("--seed", type=int, default=0, help="for --mode train")
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of seeds: --mode all trains seeds 0..N-1 (default 3); --mode report "
                             "uses seeds 0..N-1 (default: every seed folder found)")
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--safety", default="cbf", choices=["none", "cbf"])
    parser.add_argument("--stage2_curriculum", default="adaptive", choices=["fixed", "adaptive", "uniform"],
                        help="curriculum of stage 2: 'adaptive' (default, the project's method) "
                             "or the hand-designed 'fixed' easy-to-hard stages")
    parser.add_argument("--stage1_steps", type=int, default=1_000_000, help="training steps of stage 1 (sparse only)")
    parser.add_argument("--stage2_steps", type=int, default=1_000_000,
                        help="ADDITIONAL training steps of stage 2 (curriculum, on top of stage 1)")
    parser.add_argument("--eval_every", type=int, default=10, help="PPO updates between evaluations")
    parser.add_argument("--eval_episodes", type=int, default=10, help="episodes/category during training")
    parser.add_argument("--final_episodes", type=int, default=200, help="episodes/category in the final evaluation")
    parser.add_argument("--runs_dir", default="runs/protocol")
    parser.add_argument("--results_dir", default=None,
                        help="default: mirror of <runs_dir>/dim<D> under results/, e.g. results/protocol/dim2")
    return parser


def resolve_results_dir(arguments):
    """Folder for the report and figures.

    Args:
        arguments: parsed arguments of this script (uses results_dir, runs_dir, space_dim).

    Returns:
        str. --results_dir if given, else the mirror of runs_dir/dim<space_dim> under results/
        (runs/protocol/dim2 -> results/protocol/dim2).
    """
    return arguments.results_dir or results_directory_for(
        os.path.join(arguments.runs_dir, f"dim{arguments.space_dim}"))


def finished_seeds(arguments, policy_name):
    """Seeds of one policy that have a final_evaluation.csv.

    Args:
        arguments: parsed arguments of this script (--seeds, if given, is an upper bound).
        policy_name: str. One of POLICY_NAMES.

    Returns:
        list[int]. Sorted seed numbers, e.g. [0, 1, 2].
    """
    seed_limit = arguments.seeds if arguments.seeds else 1000
    return [seed for seed in range(seed_limit)
            if os.path.exists(os.path.join(policy_directory(arguments, policy_name, seed),
                                           "final_evaluation.csv"))]


def policy_directory(arguments, policy_name, seed):
    """Folder of one trained policy (same layout as run_experiments.sbatch uses).

    Args:
        arguments: parsed arguments of this script (uses runs_dir and space_dim).
        policy_name: str. One of POLICY_NAMES.
        seed: int. Random seed of the run.

    Returns:
        str. runs_dir/dim<space_dim>/<policy_name>/seed<seed>.
    """
    return os.path.join(arguments.runs_dir, f"dim{arguments.space_dim}", policy_name, f"seed{seed}")


def training_arguments(arguments, policy_name, seed):
    """Build the argument namespace that train.train() expects for one policy.

    Args:
        arguments: parsed arguments of this script.
        policy_name: str. "sparse_only" (stage 1: trained only on the sparse category) or "curriculum"
            (stage 2: continues the stage-1 policy of the same seed on all training categories,
            sampled with the --stage2_curriculum schedule).
        seed: int. Random seed of the run.

    Returns:
        argparse.Namespace with every option of train.py filled in.
    """
    train_arguments = build_argument_parser().parse_args([])
    train_arguments.space_dim = arguments.space_dim
    train_arguments.safety = arguments.safety
    train_arguments.eval_every = arguments.eval_every
    train_arguments.eval_episodes = arguments.eval_episodes
    train_arguments.seed = seed
    train_arguments.out = policy_directory(arguments, policy_name, seed)
    if policy_name == "sparse_only":
        train_arguments.total_steps = arguments.stage1_steps
        train_arguments.train_categories = [STAGE_1_CATEGORY]
        train_arguments.curriculum = "uniform"
    else:
        stage1_checkpoint = os.path.join(policy_directory(arguments, "sparse_only", seed), "model.pt")
        if not os.path.exists(stage1_checkpoint):
            raise SystemExit(f"Stage 2 continues the stage-1 policy, but {stage1_checkpoint} does not exist. "
                             f"Run '--mode train --policy sparse_only --seed {seed}' first.")
        train_arguments.total_steps = arguments.stage2_steps
        train_arguments.train_categories = None
        train_arguments.curriculum = arguments.stage2_curriculum
        train_arguments.init_checkpoint = stage1_checkpoint
    return train_arguments


def train_and_evaluate_policy(arguments, policy_name, seed):
    """Train one policy, then evaluate it on every category with the CBF filter off and on.

    Args:
        arguments: parsed arguments of this script.
        policy_name: str. One of POLICY_NAMES.
        seed: int. Random seed of the run.

    Returns:
        str. Path of the written final_evaluation.csv (columns: category, split, filter, metrics).
    """
    train_arguments = training_arguments(arguments, policy_name, seed)
    outcome = train(train_arguments)
    trained_names = ([STAGE_1_CATEGORY] if policy_name == "sparse_only"
                     else [category.name for category in TRAIN_CATEGORIES])
    result_rows = evaluate_all_categories(outcome["agent"], CBFNavEnv(outcome["env_config"]),
                                          arguments.final_episodes, trained_names, verbose=True)
    return save_result_rows_csv(result_rows, os.path.join(train_arguments.out, "final_evaluation.csv"))


# ====================================================================== aggregation
def load_protocol_results(arguments):
    """Read every finished final_evaluation.csv.

    Args:
        arguments: parsed arguments of this script (uses runs_dir, space_dim and optionally seeds).

    Returns:
        dict policy_name -> list (one entry per finished seed) of row lists as returned by
        plot_results.read_final_evaluation_csv. Policies without finished runs are omitted.
    """
    results = {}
    for policy_name in POLICY_NAMES:
        per_seed_rows = [read_final_evaluation_csv(
            os.path.join(policy_directory(arguments, policy_name, seed), "final_evaluation.csv"))
            for seed in finished_seeds(arguments, policy_name)]
        if per_seed_rows:
            results[policy_name] = per_seed_rows
    return results


def format_mean_std(values, digits=2):
    """Format per-seed values as "mean +- std" (just "mean" for a single seed).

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


# ====================================================================== report
def apply_checkpoint_settings(arguments):
    """Overwrite report settings with the values the finished runs were actually trained with.

    The report states the training steps of each stage, the safety mode and the stage-2 curriculum.
    Instead of trusting command-line defaults they are read from the metadata stored in model.pt.

    Args:
        arguments: parsed arguments of this script; stage1_steps, stage2_steps, safety and
            stage2_curriculum are updated in place when checkpoints with metadata are found.

    Returns:
        None.
    """
    import torch
    for policy_name in POLICY_NAMES:
        seeds = finished_seeds(arguments, policy_name)
        checkpoint_path = (os.path.join(policy_directory(arguments, policy_name, seeds[0]), "model.pt")
                           if seeds else None)
        if checkpoint_path and os.path.exists(checkpoint_path):
            metadata = torch.load(checkpoint_path, weights_only=False).get("metadata", {})
            arguments.safety = metadata.get("safety", arguments.safety)
            if policy_name == "sparse_only":
                arguments.stage1_steps = metadata.get("total_steps", arguments.stage1_steps)
            else:
                arguments.stage2_steps = metadata.get("total_steps", arguments.stage2_steps)
                arguments.stage2_curriculum = metadata.get("curriculum", arguments.stage2_curriculum)


def complex_category_average(policy_results, filter_state, metric_name):
    """Per-seed average of one metric over the complex categories.

    Args:
        policy_results: list (one entry per seed) of row lists from read_final_evaluation_csv.
        filter_state: str. "off" or "on".
        metric_name: str. Column of final_evaluation.csv.

    Returns:
        np.ndarray, shape (num_seeds,). Mean over COMPLEX_CATEGORIES of each seed (NaN-aware).
    """
    per_category = np.stack([metric_values(policy_results, category_name, filter_state, metric_name)
                             for category_name in COMPLEX_CATEGORIES])
    return np.nanmean(per_category, axis=0)


def build_report(arguments, results):
    """Write the two-stage report as Markdown text.

    Only numbers and their differences are reported; no conclusions are drawn automatically.
    "off" = raw policy actions are executed (what the policy itself has learned);
    "on" = the CBF safety filter is executed as well.

    Args:
        arguments: parsed arguments of this script.
        results: output of load_protocol_results.

    Returns:
        list[str]. Lines of the Markdown report.
    """
    category_names = [category.name for category in ALL_CATEGORIES]
    stage1_results = results.get("sparse_only")
    stage2_results = results.get("curriculum")
    lines = [f"# Protocol results ({arguments.space_dim}D, safety={arguments.safety})", "",
             f"- Stage 1: sparse-only training, {arguments.stage1_steps:,} steps",
             f"- Stage 2: '{arguments.stage2_curriculum}' curriculum on top of stage 1, "
             f"{arguments.stage2_steps:,} additional steps (the stage-2 policy has had "
             f"{arguments.stage1_steps + arguments.stage2_steps:,} steps in total)",
             f"- Final evaluation: {arguments.final_episodes} episodes per category on fixed seeded layouts",
             "- Seeds finished: " + ", ".join(f"{name}={len(runs)}" for name, runs in results.items()),
             "- Values are mean ± std over seeds. 'off' = raw policy action executed; "
             "'on' = CBF filter executed too.", ""]

    # ---- stage 1
    lines += ["## Stage 1 - policy trained only on the sparse environment", ""]
    if stage1_results:
        lines += ["On the category it was trained on:", ""]
        body = [[filter_state] + [format_mean_std(metric_values(stage1_results, STAGE_1_CATEGORY, filter_state, metric))
                                  for metric, _title in REPORT_METRICS] for filter_state in ("off", "on")]
        lines += markdown_table(["filter"] + [title for _metric, title in REPORT_METRICS], body)
        lines += ["", "Transfer to every other category (no further training):", ""]
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state}:", ""]
            reference_values = metric_values(stage1_results, STAGE_1_CATEGORY, filter_state, "safe_success")
            body = []
            for category_name in category_names:
                body.append([category_name + (" (trained on)" if category_name == STAGE_1_CATEGORY else "")]
                            + [format_mean_std(metric_values(stage1_results, category_name, filter_state, metric))
                               for metric, _title in REPORT_METRICS]
                            + [format_delta(reference_values,
                                            metric_values(stage1_results, category_name, filter_state, "safe_success"))])
            lines += markdown_table(["category"] + [title for _metric, title in REPORT_METRICS]
                                    + ["Δ safe success vs sparse"], body)
            lines.append("")
    else:
        lines.append("_No finished sparse_only runs._")

    # ---- stage 2
    lines += ["", f"## Stage 2 - '{arguments.stage2_curriculum}' curriculum continued from the stage-1 policy", ""]
    if stage2_results:
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state} (safe success; Δ = stage 2 - stage 1):", ""]
            body = []
            for category_name in category_names:
                stage2_values = metric_values(stage2_results, category_name, filter_state, "safe_success")
                row = [category_name, format_mean_std(stage2_values)]
                if stage1_results:
                    stage1_values = metric_values(stage1_results, category_name, filter_state, "safe_success")
                    row += [format_mean_std(stage1_values), format_delta(stage1_values, stage2_values)]
                body.append(row)
            lines += markdown_table(["category", "stage 2"] + (["stage 1", "Δ"] if stage1_results else []), body)
            lines.append("")
        if stage1_results:
            lines += ["Average over the complex categories "
                      f"({', '.join(COMPLEX_CATEGORIES)}), per seed then mean ± std:", ""]
            body = []
            for filter_state in ("off", "on"):
                for metric, title in REPORT_METRICS + (("violation_rate_near", "CBF viol. rate near obstacles"),):
                    stage1_values = complex_category_average(stage1_results, filter_state, metric)
                    stage2_values = complex_category_average(stage2_results, filter_state, metric)
                    body.append([filter_state, title, format_mean_std(stage1_values),
                                 format_mean_std(stage2_values), format_delta(stage1_values, stage2_values)])
            lines += markdown_table(["filter", "metric", "stage 1", "stage 2", "Δ"], body)
            lines.append("")
        for filter_state in ("off", "on"):
            lines += [f"Full metrics of the stage-2 policy (filter {filter_state}):", ""]
            body = [[category_name] + [format_mean_std(metric_values(stage2_results, category_name, filter_state, metric))
                                       for metric, _title in REPORT_METRICS] for category_name in category_names]
            lines += markdown_table(["category"] + [title for _metric, title in REPORT_METRICS], body)
            lines.append("")
    else:
        lines.append("_No finished curriculum runs._")

    lines += ["", "## Notes", "",
              "- Differences smaller than the seed-to-seed std are not reliable; use more seeds / episodes.",
              "- The stage-2 policy continues the stage-1 policy of the SAME seed (weights and observation statistics), "
              "so the two are paired by seed, and stage 2 has seen more training steps in total. A control that "
              "continues sparse-only training for the same extra steps is not part of this protocol.",
              "- metrics.csv / train_losses.csv of stage 2 count steps from 0 again (additional steps).",
              "- The stage-1 policy only ever sees the 2 nearest obstacles (observation mask, see src/agent.py): "
              "obstacle slots 3-5 never varied during its training. In stage 2 all slots are visible and the "
              "previously untrained input weights start learning.",
              "- In the learning-curve figures 'seen' means *categories trained on* and 'heldout' means "
              "*categories never trained on*, so these groups differ between the two stages. Compare the "
              "stages with the per-category tables above and with protocol_comparison.png.",
              "- The pooled CBF violation rate depends on the outcome mix (timeouts dilute it); see "
              "violation_rate_near and CHANGES.md section 4."]
    return lines


def write_summary_csv(arguments, results, output_path):
    """Write mean and std over seeds of every metric, per policy, category and filter setting.

    Args:
        arguments: parsed arguments of this script (unused except for documentation symmetry).
        results: output of load_protocol_results.
        output_path: str. CSV path (folders are created).

    Returns:
        str. The output path.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    rows = []
    for policy_name, per_seed_rows in results.items():
        for category in ALL_CATEGORIES:
            for filter_state in ("off", "on"):
                row = {"policy": policy_name, "category": category.name, "filter": filter_state,
                       "num_seeds": len(per_seed_rows)}
                for metric_name in SUMMARY_METRICS:
                    values = metric_values(per_seed_rows, category.name, filter_state, metric_name)
                    row[f"{metric_name}_mean"] = mean_of(values)
                    row[f"{metric_name}_std"] = std_of(values)
                rows.append(row)
    with open(output_path, "w", newline="") as output_file:
        csv_writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    return output_path




def write_report_files(arguments):
    """Aggregate finished runs and write the Markdown report, summary CSV and all figures.

    Args:
        arguments: parsed arguments of this script.

    Returns:
        None. Prints the report and the saved paths. Exits with status 1 if nothing finished yet.
    """
    import matplotlib
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    results = load_protocol_results(arguments)
    if not results:
        raise SystemExit(f"No finished runs in {arguments.runs_dir}/dim{arguments.space_dim}/*/seed*/final_evaluation.csv")
    apply_checkpoint_settings(arguments)
    report_lines = build_report(arguments, results)
    results_dir = resolve_results_dir(arguments)
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, "protocol_report.md")
    with open(report_path, "w") as report_file:
        report_file.write("\n".join(report_lines) + "\n")
    print("\n".join(report_lines))
    print("saved", report_path)
    print("saved", write_summary_csv(arguments, results, os.path.join(
        results_dir, "protocol_summary.csv")))
    print("saved", plot_protocol_comparison(results, arguments.space_dim, results_dir))
    for policy_name in POLICY_NAMES:
        policy_results_dir = os.path.join(results_dir, policy_name)
        make_all_plots(arguments.runs_dir, arguments.space_dim, policy_results_dir,
                       method_names=(policy_name,))


def main():
    """Command-line entry point (see the module docstring for the modes).

    Args:
        None (reads the command line).

    Returns:
        None.
    """
    arguments = build_parser().parse_args()
    if arguments.mode == "train":
        if arguments.policy is None:
            raise SystemExit("--mode train needs --policy sparse_only (stage 1) or curriculum (stage 2)")
        train_and_evaluate_policy(arguments, arguments.policy, arguments.seed)
        return
    if arguments.mode == "all":
        for seed in range(arguments.seeds or 3):            # stage 2 needs the stage-1 checkpoint of its seed
            for policy_name in POLICY_NAMES:
                print(f"\n===== {policy_name} (stage {POLICY_NAMES.index(policy_name) + 1}), seed {seed} =====")
                train_and_evaluate_policy(arguments, policy_name, seed)
    write_report_files(arguments)


if __name__ == "__main__":
    main()
