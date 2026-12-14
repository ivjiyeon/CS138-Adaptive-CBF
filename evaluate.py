"""Evaluation: per-category safety and task metrics for a policy (used by train.py and as a CLI).

    python evaluate.py --checkpoint runs/dim2/cbf_adaptive/seed0/model.pt --episodes 50 \\
                       --output_csv runs/dim2/cbf_adaptive/seed0/final_evaluation.csv \\
                       --results_dir results

Besides the console table / CSV it saves two report-ready files in --results_dir:
    eval_<run_name>.png   bar charts per category, CBF filter off vs. on, held-out shaded
    eval_<run_name>.tex   LaTeX table (needs \\usepackage{booktabs})
"""
import argparse
import csv
import os

import numpy as np
import torch

from src.agent import PPOAgent
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig
from src.env import CBFNavEnv


def run_episodes(agent, env, category_index, num_episodes, apply_filter, base_seed=10_000):
    """Evaluate a policy deterministically on fixed (seeded) layouts of one category.

    Episode k uses seed base_seed + k, so repeated evaluations see identical layouts and
    results are comparable across training time and across methods. The env's previous
    apply_filter setting is restored afterwards.

    Args:
        agent: PPOAgent. Policy to evaluate (uses the deterministic mean action).
        env: CBFNavEnv. Environment to run in (should be a separate eval instance).
        category_index: int. Index into env.categories.
        num_episodes: int. Number of episodes to run.
        apply_filter: bool. True -> execute CBF-filtered actions; False -> execute raw policy
            actions (measures whether the policy internalized safety).
        base_seed: int. Seed offset for the layouts.

    Returns:
        dict with
            violation_rate: fraction of steps where the raw action violates a CBF constraint (Eq. 7),
            violation_magnitude: mean violation magnitude per step (Eq. 8),
            intervention_magnitude: mean squared raw-vs-safe action difference per step (Eq. 9),
            collision_rate: fraction of episodes ending in a collision,
            goal_rate: fraction of episodes reaching the goal (safe or not),
            safe_success: fraction reaching the goal with no collision and no CBF-set violation,
            path_efficiency: mean (start-goal distance / travelled distance) over successful
                episodes (NaN if none succeeded); a proxy for the shortest-feasible-path ratio,
            episode_return: mean undiscounted episode return under the training reward,
            value_loss: evaluation loss of the critic, the mean squared error between its
                value estimates and the discounted returns actually obtained,
            cbf_penalty: mean per-step CBF penalty -cbf_reward (>= 0; lower is safer).    """
    previous_filter_setting, env.apply_filter = env.apply_filter, apply_filter
    total_steps = violating_steps = 0
    collisions = goal_reaches = safe_successes = 0
    violation_magnitude_sum = intervention_magnitude_sum = 0.0
    path_efficiencies = []
    episode_returns = []
    squared_value_errors = []
    cbf_penalty_sum = 0.0
    discount_gamma = agent.config.discount_gamma

    for episode_index in range(num_episodes):
        observation, _reset_info = env.reset(seed=base_seed + episode_index,
                                             options={"category": category_index})
        episode_over = False
        episode_rewards, episode_values = [], []
        while not episode_over:
            action, _log_prob, value_estimate = agent.select_action(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_over = terminated or truncated
            episode_rewards.append(reward)
            episode_values.append(value_estimate)
            cbf_penalty_sum -= info["cbf_reward"]
            total_steps += 1
            violating_steps += info["cbf_margin"] < 0
            violation_magnitude_sum += info["violation_magnitude"]
            intervention_magnitude_sum += info["intervention_magnitude"]
        # Discounted return actually obtained from each step (bootstrapped if the time limit cut the
        # episode), compared with the critic's estimate to get the evaluation value loss.
        running_return = 0.0 if terminated else agent.estimate_value(observation)
        for step_reward, step_value in zip(reversed(episode_rewards), reversed(episode_values)):
            running_return = step_reward + discount_gamma * running_return
            squared_value_errors.append((step_value - running_return) ** 2)
        episode_returns.append(float(np.sum(episode_rewards)))
        collisions += info["collided"]
        goal_reaches += info["reached_goal"]
        safe_successes += info["safe_success"]
        if info["reached_goal"] and not info["collided"]:
            path_efficiencies.append(info["path_efficiency"])

    env.apply_filter = previous_filter_setting
    return {
        "violation_rate": violating_steps / total_steps,
        "violation_magnitude": violation_magnitude_sum / total_steps,
        "intervention_magnitude": intervention_magnitude_sum / total_steps,
        "collision_rate": collisions / num_episodes,
        "goal_rate": goal_reaches / num_episodes,
        "safe_success": safe_successes / num_episodes,
        "path_efficiency": float(np.mean(path_efficiencies)) if path_efficiencies else float("nan"),
        "episode_return": float(np.mean(episode_returns)),
        "value_loss": float(np.mean(squared_value_errors)),
        "cbf_penalty": cbf_penalty_sum / total_steps,
    }


TABLE_METRICS = ("safe_success", "goal_rate", "collision_rate", "violation_rate",
                 "violation_magnitude", "intervention_magnitude", "path_efficiency")


def derive_run_name(checkpoint_path):
    """Build a short run name from a checkpoint path so output files do not overwrite each other.

    Example: runs/dim2/cbf_adaptive/seed0/model.pt -> "dim2_cbf_adaptive_seed0".

    Args:
        checkpoint_path: str. Path of the saved model.pt.

    Returns:
        str. The last three folder names of the checkpoint's directory joined by underscores.
    """
    run_directory = os.path.dirname(os.path.abspath(checkpoint_path))
    directory_parts = [part for part in run_directory.split(os.sep) if part][-3:]
    return "_".join(directory_parts)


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

    column_titles = ["Category", "Filter", "Safe succ.", "Goal", "Collision",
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


def trained_category_names(checkpoint):
    """Names of the categories a saved policy was trained on.

    Args:
        checkpoint: dict loaded with torch.load from a model.pt written by train.py.

    Returns:
        list[str]. Names stored in the checkpoint metadata ("train_categories"); for older
        checkpoints without metadata, all names in TRAIN_CATEGORIES.
    """
    stored_names = checkpoint.get("metadata", {}).get("train_categories")
    return list(stored_names) if stored_names else [category.name for category in TRAIN_CATEGORIES]


def evaluate_all_categories(agent, env, num_episodes, trained_names, verbose=False):
    """Evaluate a policy on every category with the CBF filter off and on.

    Args:
        agent: PPOAgent (or any object with select_action / estimate_value / config).
        env: CBFNavEnv whose categories are ALL_CATEGORIES.
        num_episodes: int. Episodes per category and filter setting.
        trained_names: list[str]. Categories the policy was trained on; they get split
            "seen", all others "heldout" (never trained on).
        verbose: bool. True -> print one table row per result.

    Returns:
        list of dicts with keys category, split ("seen"/"heldout"), filter ("off"/"on") and the
        metrics of run_episodes, ordered by category and then filter off, filter on.
    """
    result_rows = []
    if verbose:
        print(f"{'category':26s} {'filter':6s} {'collis':>7s} {'goal':>6s} {'safe':>6s} "
              f"{'viol_rt':>8s} {'viol_mag':>9s} {'interv':>7s} {'pathEff':>8s}")
    for category_index, category in enumerate(ALL_CATEGORIES):
        is_seen = category.name in trained_names
        for filter_enabled in (False, True):
            result = run_episodes(agent, env, category_index, num_episodes,
                                  apply_filter=filter_enabled)
            result_rows.append({"category": category.name,
                                "split": "seen" if is_seen else "heldout",
                                "filter": "on" if filter_enabled else "off", **result})
            if verbose:
                label = category.name + ("" if is_seen else " (not trained on)")
                print(f"{label:26s} {'on' if filter_enabled else 'off':6s} "
                      f"{result['collision_rate']:7.2f} {result['goal_rate']:6.2f} "
                      f"{result['safe_success']:6.2f} {result['violation_rate']:8.3f} "
                      f"{result['violation_magnitude']:9.3f} {result['intervention_magnitude']:7.3f} "
                      f"{result['path_efficiency']:8.2f}")
    return result_rows


def save_result_rows_csv(result_rows, output_path):
    """Write evaluation rows (from evaluate_all_categories) to a CSV file.

    Args:
        result_rows: list of dicts, all with the same keys.
        output_path: str. CSV path (folders are created).

    Returns:
        str. The output path.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="") as output_file:
        csv_writer = csv.DictWriter(output_file, fieldnames=list(result_rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(result_rows)
    return output_path


def main():
    """Command-line entry point: evaluate a saved checkpoint on all categories.

    Prints one row per (category, filter on/off) with the metrics from run_episodes. Optionally
    saves them as CSV (columns: category, split, filter, then the metric names; read by
    plot_results.py) and, unless --skip_figures is given, writes the report figure and LaTeX
    table to --results_dir.

    Args:
        None (reads --checkpoint, --episodes, --output_csv, --results_dir, --skip_figures
        from the command line).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="path to model.pt saved by train.py")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output_csv", default=None, help="optional path to save the table as CSV")
    parser.add_argument("--results_dir", default="results", help="folder for the figure and .tex table")
    parser.add_argument("--skip_figures", action="store_true", help="do not write the figure / .tex")
    arguments = parser.parse_args()

    # The checkpoint stores the EnvConfig so the same environment can be rebuilt here.
    checkpoint = torch.load(arguments.checkpoint, weights_only=False)
    env = CBFNavEnv(EnvConfig(**checkpoint["env_config"]))
    agent, _env_config = PPOAgent.load(arguments.checkpoint, env.observation_space.shape[0],
                                       env.action_space.shape[0])

    result_rows = evaluate_all_categories(agent, env, arguments.episodes,
                                          trained_category_names(checkpoint), verbose=True)
    if arguments.output_csv:
        save_result_rows_csv(result_rows, arguments.output_csv)

    if not arguments.skip_figures:
        import matplotlib
        matplotlib.use("Agg")  # no display needed (e.g. on a cluster)
        run_name = derive_run_name(arguments.checkpoint)
        figure_path = plot_evaluation(result_rows, run_name,
                                      os.path.join(arguments.results_dir, f"eval_{run_name}.png"))
        table_path = write_latex_table(result_rows, run_name, arguments.episodes,
                                       os.path.join(arguments.results_dir, f"eval_{run_name}.tex"))
        print("saved", figure_path)
        print("saved", table_path)


if __name__ == "__main__":
    main()
