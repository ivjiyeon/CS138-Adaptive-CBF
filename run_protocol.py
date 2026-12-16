"""The three-stage experiment of the project, end to end.

  Stage 1  Train a policy ONLY on the sparse environment and evaluate it there.
  Stage 2  Take that policy and run it on the dense environment (and all other categories);
           record how it performs.
  Stage 3  Train a NEW policy with the ADAPTIVE curriculum (default; --stage3_curriculum fixed gives the
           hand-designed easy-to-hard schedule sparse -> medium -> dense ->
           narrow -> dense_noisy) and evaluate it on the complex environments; record the results
           and compare them with the stage-1 policy.

Both policies use the same safety mode, number of training steps and PPO settings, so the only
difference is which environments they were trained on.

Usage:
    python run_protocol.py --mode all --seeds 3 --total_steps 1000000     # everything, sequentially
    python run_protocol.py --mode train --policy sparse_only --seed 0     # one job (see run_protocol.sbatch)
    python run_protocol.py --mode train --policy curriculum  --seed 0
    python run_protocol.py --mode report                                  # aggregate finished runs (seeds auto-detected)

Files written (the results folder mirrors the runs folder, see src/paths.py):
    runs/protocol/dim<D>/<policy>/seed<N>/       model.pt, metrics.csv, train_losses.csv, final_evaluation.csv
    results/protocol/dim<D>/protocol_report.md      tables for the three stages
    results/protocol/dim<D>/protocol_summary.csv    the same numbers as CSV
    results/protocol/dim<D>/protocol_comparison.png bars per category, both policies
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
STAGE_2_CATEGORY = "dense"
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
    parser = argparse.ArgumentParser(description="Sparse-only vs. curriculum training protocol")
    parser.add_argument("--mode", choices=["all", "train", "report"], default="all",
                        help="all = train every policy/seed then report; train = one policy/seed; "
                             "report = aggregate finished runs")
    parser.add_argument("--policy", choices=POLICY_NAMES, default=None, help="for --mode train")
    parser.add_argument("--seed", type=int, default=0, help="for --mode train")
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of seeds: --mode all trains seeds 0..N-1 (default 3); --mode report "
                             "uses seeds 0..N-1 (default: every seed folder found)")
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--safety", default="cbf", choices=["none", "cbf"])
    parser.add_argument("--stage3_curriculum", default="adaptive", choices=["fixed", "adaptive", "uniform"],
                        help="curriculum of the stage-3 policy: 'adaptive' (default, the project's method) "
                             "or the hand-designed 'fixed' easy-to-hard stages")
    parser.add_argument("--total_steps", type=int, default=1_000_000, help="same for both policies")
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
        policy_name: str. "sparse_only" (trained only on the sparse category) or "curriculum"
            (all training categories, sampled with the --stage3_curriculum schedule).
        seed: int. Random seed of the run.

    Returns:
        argparse.Namespace with every option of train.py filled in.
    """
    train_arguments = build_argument_parser().parse_args([])
    train_arguments.space_dim = arguments.space_dim
    train_arguments.safety = arguments.safety
    train_arguments.total_steps = arguments.total_steps
    train_arguments.eval_every = arguments.eval_every
    train_arguments.eval_episodes = arguments.eval_episodes
    train_arguments.seed = seed
    train_arguments.out = policy_directory(arguments, policy_name, seed)
    if policy_name == "sparse_only":
        train_arguments.train_categories = [STAGE_1_CATEGORY]
        train_arguments.curriculum = "uniform"
    else:
        train_arguments.train_categories = None
        train_arguments.curriculum = arguments.stage3_curriculum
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

    The report states the number of training steps, the safety mode and the stage-3 curriculum.
    Instead of trusting command-line defaults they are read from the metadata stored in model.pt.

    Args:
        arguments: parsed arguments of this script; total_steps, safety and stage3_curriculum
            are updated in place when a checkpoint with metadata is found.

    Returns:
        None.
    """
    import torch
    for policy_name in ("curriculum", "sparse_only"):
        seeds = finished_seeds(arguments, policy_name)
        checkpoint_path = (os.path.join(policy_directory(arguments, policy_name, seeds[0]), "model.pt")
                           if seeds else None)
        if checkpoint_path and os.path.exists(checkpoint_path):
            metadata = torch.load(checkpoint_path, weights_only=False).get("metadata", {})
            arguments.total_steps = metadata.get("total_steps", arguments.total_steps)
            arguments.safety = metadata.get("safety", arguments.safety)
            if policy_name == "curriculum":
                arguments.stage3_curriculum = metadata.get("curriculum", arguments.stage3_curriculum)
            return


def build_report(arguments, results):
    """Write the three-stage report as Markdown text.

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
    sparse_policy = results.get("sparse_only")
    curriculum_policy = results.get("curriculum")
    lines = [f"# Protocol results ({arguments.space_dim}D, safety={arguments.safety})", "",
             f"- Training steps per policy: {arguments.total_steps:,}",
             f"- Final evaluation: {arguments.final_episodes} episodes per category on fixed seeded layouts",
             "- Seeds finished: " + ", ".join(f"{name}={len(runs)}" for name, runs in results.items()),
             "- Values are mean ± std over seeds. 'off' = raw policy action executed; "
             "'on' = CBF filter executed too.", ""]

    # ---- stage 1
    lines += ["## Stage 1 - policy trained only on the sparse environment, evaluated on sparse", ""]
    if sparse_policy:
        body = []
        for filter_state in ("off", "on"):
            body.append([filter_state] + [format_mean_std(metric_values(sparse_policy, STAGE_1_CATEGORY, filter_state, metric))
                                          for metric, _title in REPORT_METRICS])
        lines += markdown_table(["filter"] + [title for _metric, title in REPORT_METRICS], body)
    else:
        lines.append("_No finished sparse_only runs._")

    # ---- stage 2
    lines += ["", "## Stage 2 - the same policy on denser environments", ""]
    if sparse_policy:
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state}:", ""]
            body = []
            reference_values = metric_values(sparse_policy, STAGE_1_CATEGORY, filter_state, "safe_success")
            for category_name in category_names:
                body.append([category_name + (" (trained on)" if category_name == STAGE_1_CATEGORY else "")]
                            + [format_mean_std(metric_values(sparse_policy, category_name, filter_state, metric))
                               for metric, _title in REPORT_METRICS]
                            + [format_delta(reference_values,
                                            metric_values(sparse_policy, category_name, filter_state, "safe_success"))])
            lines += markdown_table(["category"] + [title for _metric, title in REPORT_METRICS]
                                    + ["Δ safe success vs sparse"], body)
            lines.append("")
        dense_off = metric_values(sparse_policy, STAGE_2_CATEGORY, "off", "safe_success")
        sparse_off = metric_values(sparse_policy, STAGE_1_CATEGORY, "off", "safe_success")
        lines.append(f"Key numbers (filter off): safe success {format_mean_std(sparse_off)} on sparse -> "
                     f"{format_mean_std(dense_off)} on dense ({format_delta(sparse_off, dense_off)}).")
    else:
        lines.append("_No finished sparse_only runs._")

    # ---- stage 3
    lines += ["", f"## Stage 3 - policy trained with the '{arguments.stage3_curriculum}' curriculum, "
                  "evaluated on the complex environments", ""]
    if curriculum_policy:
        for filter_state in ("off", "on"):
            lines += [f"Filter {filter_state} (safe success; Δ = curriculum - sparse_only):", ""]
            body = []
            for category_name in COMPLEX_CATEGORIES:
                curriculum_values = metric_values(curriculum_policy, category_name, filter_state, "safe_success")
                row = [category_name, format_mean_std(curriculum_values)]
                if sparse_policy:
                    sparse_values = metric_values(sparse_policy, category_name, filter_state, "safe_success")
                    row += [format_mean_std(sparse_values), format_delta(sparse_values, curriculum_values)]
                body.append(row)
            header = ["category", "curriculum"] + (["sparse_only", "Δ"] if sparse_policy else [])
            lines += markdown_table(header, body)
            lines.append("")
        lines += ["Full metrics of the curriculum policy (filter off):", ""]
        body = [[category_name] + [format_mean_std(metric_values(curriculum_policy, category_name, "off", metric))
                                   for metric, _title in REPORT_METRICS] for category_name in category_names]
        lines += markdown_table(["category"] + [title for _metric, title in REPORT_METRICS], body)
    else:
        lines.append("_No finished curriculum runs._")

    lines += ["", "## Notes", "",
              "- Differences smaller than the seed-to-seed std are not reliable; use more seeds / episodes.",
              "- In the learning-curve figures 'seen' means *categories trained on* and 'heldout' means "
              "*categories never trained on*, so these groups differ between the two policies. Compare the "
              "policies with the per-category tables above and with dim*_protocol_comparison.png.",
              "- Policies are compared at an equal number of training steps.",
              "- The sparse_only policy only ever sees the 2 nearest obstacles (observation mask, see "
              "src/agent.py): obstacle slots 3-5 never varied during its training, so feeding them to the "
              "network would be undefined input, not evidence of poor transfer. (With the old normalizer "
              "this artefact alone dropped its safe success from 0.83 to 0.03 on 'medium'.)",
              "- Stage 3 with the default --stage3_curriculum adaptive trains the same policy as 'cbf_adaptive' "
              "in run_experiments.sbatch (same seeds -> identical results; with 'fixed' it equals 'cbf_fixed'); "
              "reuse those runs to save compute."]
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
    """Command-line entry point (see the module docstring for the three modes).

    Args:
        None (reads the command line).

    Returns:
        None.
    """
    arguments = build_parser().parse_args()
    if arguments.mode == "train":
        if arguments.policy is None:
            raise SystemExit("--mode train needs --policy sparse_only or curriculum")
        train_and_evaluate_policy(arguments, arguments.policy, arguments.seed)
        return
    if arguments.mode == "all":
        for policy_name in POLICY_NAMES:
            for seed in range(arguments.seeds or 3):
                print(f"\n===== {policy_name}, seed {seed} =====")
                train_and_evaluate_policy(arguments, policy_name, seed)
    write_report_files(arguments)


if __name__ == "__main__":
    main()
