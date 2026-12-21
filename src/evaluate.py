"""Evaluation: per-category safety and task metrics for a policy (used by train_parallel.py and as a CLI).

    python -m src.evaluate --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt --episodes 50 \\
                       --output_csv runs/experiments/dim2/cbf_adaptive/seed0/final_evaluation.csv

Besides the console table / CSV it saves two report-ready files. By default they go to the folder
that MIRRORS the run folder (see src/paths.py), here results/experiments/dim2/cbf_adaptive/seed0/:
    eval_<run_name>.png   bar charts per category, CBF filter off vs. on, never-trained-on shaded
    eval_<run_name>.tex   LaTeX table (needs \\usepackage{booktabs})
With --reuse_csv an existing --output_csv is read instead of running the episodes again, which
regenerates the figure and table in a few seconds.
"""
import argparse
import csv
import os

import numpy as np
import torch

from src.agent import PPOAgent
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig
from src.env import CBFNavEnv
from src.paths import derive_run_name, results_directory_for
from src.plotting import plot_evaluation, read_final_evaluation_csv, write_latex_table

NEAR_OBSTACLE_CLEARANCE = 1.0  # steps with an obstacle surface closer than this count as "near obstacle"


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
            violation_rate: fraction of ALL steps where the raw action violates a CBF constraint (Eq. 7).
                Pooled over steps, so it depends on the outcome mix: long timeouts far from obstacles
                dilute it, short collision episodes concentrate it. Compare policies with the three
                exposure-aware metrics below,
            near_obstacle_share: fraction of steps spent closer than NEAR_OBSTACLE_CLEARANCE to an
                obstacle surface (how much the policy exposes itself to danger),
            violation_rate_near: violation rate over those near-obstacle steps only (NaN if never near),
            episode_violation_rate: mean over episodes of each episode's own violation rate,
            violation_magnitude: mean violation magnitude per step (Eq. 8),
            intervention_magnitude: mean squared raw-vs-safe action difference per step (Eq. 9),
            collision_rate: fraction of episodes ending in a collision,
            goal_rate: fraction of episodes reaching the goal (safe or not),
            timeout_rate: fraction of episodes that neither collided nor reached the goal within the
                time limit (stuck or dithering; the dominant failure mode when the CBF filter is on),
            safe_success: fraction reaching the goal with no collision and no CBF-set violation,
            path_efficiency: mean over successful episodes of (start-goal distance - goal_radius) /
                travelled distance, in (0, 1] (NaN if none succeeded). Averaged over successes only,
                so compare it together with goal_rate,
            episode_return: mean undiscounted episode return under the training reward,
            value_loss: evaluation loss of the critic, the mean squared error between its
                value estimates and the discounted returns actually obtained,
            cbf_penalty: mean per-step CBF penalty -cbf_reward (>= 0; lower is safer).    """
    previous_filter_setting, env.apply_filter = env.apply_filter, apply_filter
    total_steps = violating_steps = 0
    collisions = goal_reaches = safe_successes = 0
    violation_magnitude_sum = intervention_magnitude_sum = 0.0
    near_steps = near_violating_steps = 0
    episode_violation_rates = []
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
        episode_steps = episode_violating_steps = 0
        while not episode_over:
            action, _log_prob, value_estimate = agent.select_action(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_over = terminated or truncated
            episode_rewards.append(reward)
            episode_values.append(value_estimate)
            cbf_penalty_sum -= info["cbf_reward"]
            total_steps += 1
            violating_steps += info["cbf_margin"] < 0
            episode_steps += 1
            episode_violating_steps += info["cbf_margin"] < 0
            if info["clearance"] < NEAR_OBSTACLE_CLEARANCE:
                near_steps += 1
                near_violating_steps += info["cbf_margin"] < 0
            violation_magnitude_sum += info["violation_magnitude"]
            intervention_magnitude_sum += info["intervention_magnitude"]
        # Discounted return actually obtained from each step (bootstrapped if the time limit cut the
        # episode), compared with the critic's estimate to get the evaluation value loss.
        running_return = 0.0 if terminated else agent.estimate_value(observation)
        for step_reward, step_value in zip(reversed(episode_rewards), reversed(episode_values)):
            running_return = step_reward + discount_gamma * running_return
            squared_value_errors.append((step_value - running_return) ** 2)
        episode_returns.append(float(np.sum(episode_rewards)))
        episode_violation_rates.append(episode_violating_steps / episode_steps)
        collisions += info["collided"]
        goal_reaches += info["reached_goal"]
        safe_successes += info["safe_success"]
        if info["reached_goal"] and not info["collided"]:
            path_efficiencies.append(info["path_efficiency"])

    env.apply_filter = previous_filter_setting
    return {
        "violation_rate": violating_steps / total_steps,
        "near_obstacle_share": near_steps / total_steps,
        "violation_rate_near": near_violating_steps / near_steps if near_steps else float("nan"),
        "episode_violation_rate": float(np.mean(episode_violation_rates)),
        "violation_magnitude": violation_magnitude_sum / total_steps,
        "intervention_magnitude": intervention_magnitude_sum / total_steps,
        "collision_rate": collisions / num_episodes,
        "goal_rate": goal_reaches / num_episodes,
        "timeout_rate": 1.0 - (goal_reaches + collisions) / num_episodes,
        "safe_success": safe_successes / num_episodes,
        "path_efficiency": float(np.mean(path_efficiencies)) if path_efficiencies else float("nan"),
        "episode_return": float(np.mean(episode_returns)),
        "value_loss": float(np.mean(squared_value_errors)),
        "cbf_penalty": cbf_penalty_sum / total_steps,
    }


def trained_category_names(checkpoint):
    """Names of the categories a saved policy was trained on.

    Args:
        checkpoint: dict loaded with torch.load from a model.pt written by train_parallel.py.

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
        category_label_width = max(
            len(category.name) + (0 if category.name in trained_names else len(" (not trained on)"))
            for category in ALL_CATEGORIES
        )
        print(f"{'category':{category_label_width}s} {'filter':6s} {'collis':>7s} {'goal':>6s} {'tmout':>6s} {'safe':>6s} "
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
                print(f"{label:{category_label_width}s} {'on' if filter_enabled else 'off':6s} "
                      f"{result['collision_rate']:7.2f} {result['goal_rate']:6.2f} "
                      f"{result['timeout_rate']:6.2f} {result['safe_success']:6.2f} {result['violation_rate']:8.3f} "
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
        None (reads --checkpoint, --episodes, --output_csv, --results_dir, --reuse_csv,
        --skip_figures from the command line).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="path to model.pt saved by train_parallel.py")
    parser.add_argument("--episodes", type=int, default=200,
                        help="episodes per category and filter setting (200 gives a 95%% interval of about +-0.07 at p=0.5)")
    parser.add_argument("--output_csv", default=None, help="optional path to save the table as CSV")
    parser.add_argument("--results_dir", default=None,
                        help="folder for the figure and .tex table (default: mirror of the checkpoint "
                             "folder under results/)")
    parser.add_argument("--reuse_csv", action="store_true",
                        help="if --output_csv already exists, read it instead of running the episodes")
    parser.add_argument("--skip_figures", action="store_true", help="do not write the figure / .tex")
    arguments = parser.parse_args()

    # The checkpoint stores the EnvConfig so the same environment can be rebuilt here.
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=False)
    env = CBFNavEnv(EnvConfig(**checkpoint["env_config"]))
    agent, _env_config = PPOAgent.load(arguments.checkpoint, env.observation_space.shape[0],
                                       env.action_space.shape[0])

    if arguments.reuse_csv and arguments.output_csv and os.path.exists(arguments.output_csv):
        print(f"reusing {arguments.output_csv} (no episodes are run)")
        result_rows = read_final_evaluation_csv(arguments.output_csv)
    else:
        result_rows = evaluate_all_categories(agent, env, arguments.episodes,
                                              trained_category_names(checkpoint), verbose=True)
        if arguments.output_csv:
            save_result_rows_csv(result_rows, arguments.output_csv)

    if not arguments.skip_figures:
        import matplotlib
        matplotlib.use("Agg")  # no display needed (e.g. on a cluster)
        run_name = derive_run_name(arguments.checkpoint)
        results_dir = arguments.results_dir or results_directory_for(os.path.dirname(arguments.checkpoint))
        figure_path = plot_evaluation(result_rows, run_name,
                                      os.path.join(results_dir, f"eval_{run_name}.png"))
        table_path = write_latex_table(result_rows, run_name, arguments.episodes,
                                       os.path.join(results_dir, f"eval_{run_name}.tex"))
        print("saved", figure_path)
        print("saved", table_path)


if __name__ == "__main__":
    main()
