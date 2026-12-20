"""Why is the CBF violation rate higher with the filter ON than OFF? (step-level diagnosis)

The violation rate is the fraction of steps whose RAW policy action violates the CBF condition
    m = grad(h) . u_raw + alpha * h < 0.
It is measured on the raw action in both settings, so for one checkpoint the only difference between
"filter off" and "filter on" is which action is executed, hence which states are visited. This script
replays the same layouts in both settings and splits the gap into
  * a state-distribution effect (how many steps are spent close to an obstacle / on the safe-set boundary), and
  * a within-state effect (violation rate at the same distance to the obstacle).

Usage:
    python diagnose_filter_violation.py --runs_dir runs/experiments --space_dim 2 \
        --methods rl cbf cbf_adaptive --output_dir results/experiments/dim2
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.agent import PPOAgent
from src.config import ALL_CATEGORIES, EnvConfig
from src.env import CBFNavEnv

BARRIER_BIN_EDGES = [-np.inf, 0.0, 0.05, 0.15, 0.4, 1.0, np.inf]
BARRIER_BIN_LABELS = ["h<0 (inside d_min)", "0-0.05 (on boundary)", "0.05-0.15", "0.15-0.4", "0.4-1.0", ">1.0 (far)"]


def collect_steps(checkpoint_path, category_name, apply_filter, num_episodes):
    """Run deterministic episodes and record one row per environment step.

    Args:
        checkpoint_path: str. Path to a model.pt written by train.py.
        category_name: str. Category to evaluate (e.g. "dense").
        apply_filter: bool. Execute the CBF-filtered action (True) or the raw action (False).
        num_episodes: int. Number of layouts (seeds 10000 ... 10000 + num_episodes - 1, the same in both settings).

    Returns:
        pd.DataFrame with columns episode, step, barrier_value (h = clearance - d_min) and violating (bool).
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    env = CBFNavEnv(EnvConfig(**checkpoint["env_config"]))
    agent, _ = PPOAgent.load(checkpoint_path, env.observation_space.shape[0], env.action_space.shape[0])
    env.apply_filter = apply_filter
    category_index = [category.name for category in ALL_CATEGORIES].index(category_name)
    rows = []
    for episode in range(num_episodes):
        observation, _ = env.reset(seed=10000 + episode, options={"category": category_index})
        episode_over, step = False, 0
        while not episode_over:
            action, _, _ = agent.select_action(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
            episode_over = terminated or truncated
            rows.append((episode, step, info["clearance"] - env.config.min_safety_distance,
                         bool(info["cbf_margin"] < 0)))
            step += 1
    return pd.DataFrame(rows, columns=["episode", "step", "barrier_value", "violating"])


def bin_statistics(steps):
    """Share of steps and violation rate inside each barrier-value bin, for filter off and on.

    Args:
        steps: pd.DataFrame with columns barrier_value, violating and filter ("off" / "on").

    Returns:
        pd.DataFrame indexed by bin label with columns share_off, share_on, rate_off, rate_on.
    """
    steps = steps.assign(barrier_bin=pd.cut(steps["barrier_value"], BARRIER_BIN_EDGES, labels=BARRIER_BIN_LABELS))
    grouped = steps.groupby(["barrier_bin", "filter"], observed=False)["violating"].agg(["size", "mean"])
    grouped = grouped.unstack("filter")
    result = pd.DataFrame({
        "share_off": grouped[("size", "off")] / grouped[("size", "off")].sum(),
        "share_on": grouped[("size", "on")] / grouped[("size", "on")].sum(),
        "rate_off": grouped[("mean", "off")], "rate_on": grouped[("mean", "on")]})
    return result.fillna(0.0)


def decompose_gap(statistics):
    """Split (violation rate ON) - (violation rate OFF) into state-distribution and within-bin effects.

    Args:
        statistics: pd.DataFrame from bin_statistics.

    Returns:
        dict with rate_off, rate_on, state_distribution_effect (ON bin shares with OFF bin rates minus
        OFF rate) and within_bin_effect (OFF bin shares with ON bin rates minus OFF rate). The two
        effects do not add up exactly to the gap; the remainder is their interaction.
    """
    rate_off = float((statistics.share_off * statistics.rate_off).sum())
    rate_on = float((statistics.share_on * statistics.rate_on).sum())
    return {"rate_off": rate_off, "rate_on": rate_on,
            "state_distribution_effect": float((statistics.share_on * statistics.rate_off).sum()) - rate_off,
            "within_bin_effect": float((statistics.share_off * statistics.rate_on).sum()) - rate_off}


def plot_statistics(statistics, steps, output_path):
    """Three panels: share of steps per bin, violation rate per bin, violation rate over episode time.

    Args:
        statistics: pd.DataFrame from bin_statistics.
        steps: pd.DataFrame with columns step, violating, filter.
        output_path: str. PNG path.

    Returns:
        None. Writes the figure.
    """
    figure, (share_axis, rate_axis, time_axis) = plt.subplots(1, 3, figsize=(17, 4.6))
    positions = np.arange(len(statistics))
    for axis, prefix, title in ((share_axis, "share", "where the robot spends its steps"),
                                (rate_axis, "rate", "violation rate inside each bin")):
        axis.bar(positions - 0.2, statistics[f"{prefix}_off"], 0.4, label="filter OFF", color="#ff7f0e")
        axis.bar(positions + 0.2, statistics[f"{prefix}_on"], 0.4, label="filter ON", color="#1f77b4")
        axis.set_xticks(positions)
        axis.set_xticklabels(statistics.index, rotation=30, ha="right", fontsize=8)
        axis.set_title(title)
    share_axis.set_ylabel("share of steps")
    rate_axis.set_ylabel("fraction of steps violating the CBF condition")
    share_axis.legend()
    time_bins = pd.cut(steps["step"], [-1, 19, 59, 10_000], labels=["steps 0-19", "steps 20-59", "steps >= 60"])
    by_time = steps.groupby([time_bins, "filter"], observed=False)["violating"].mean().unstack()
    by_time[["off", "on"]].plot.bar(ax=time_axis, color=["#ff7f0e", "#1f77b4"], rot=0, legend=False)
    time_axis.set_title("violation rate over episode time\n(identical states at the start, then they diverge)")
    figure.suptitle("Why the violation rate is higher with the filter on")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    """Command-line entry point.

    Args:
        None (reads the options from the command line).

    Returns:
        None. Prints the decomposition and writes diagnose_filter_violation.png to --output_dir.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs/parallel/project")
    parser.add_argument("--space_dim", type=int, default=2)
    parser.add_argument("--methods", nargs="+", default=["cbf", "cbf_learnability"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--categories", nargs="+", default=["medium", "dense", "narrow", "heldout_dense"])
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--output_dir", default="results/experiments/dim2")
    arguments = parser.parse_args()

    frames = []
    for method in arguments.methods:
        for seed in range(arguments.seeds):
            checkpoint_path = os.path.join(arguments.runs_dir, f"dim{arguments.space_dim}", method,
                                           f"seed{seed}", "model.pt")
            for category_name in arguments.categories:
                for apply_filter in (False, True):
                    frame = collect_steps(checkpoint_path, category_name, apply_filter, arguments.episodes)
                    frame["filter"] = "on" if apply_filter else "off"
                    frames.append(frame)
    steps = pd.concat(frames, ignore_index=True)

    statistics = bin_statistics(steps)
    gap = decompose_gap(statistics)
    early = steps[steps.step < 20].groupby("filter").violating.mean()
    print(statistics.round(3).to_string())
    print(f"violation rate OFF {gap['rate_off']:.3f} -> ON {gap['rate_on']:.3f}")
    print(f"  state-distribution effect {gap['state_distribution_effect']:+.3f}, "
          f"within-bin effect {gap['within_bin_effect']:+.3f}")
    print(f"first 20 steps (same states): OFF {early['off']:.3f}, ON {early['on']:.3f}")
    os.makedirs(arguments.output_dir, exist_ok=True)
    output_path = os.path.join(arguments.output_dir, "diagnose_filter_violation.png")
    plot_statistics(statistics, steps, output_path)
    print("saved", output_path)


if __name__ == "__main__":
    main()
