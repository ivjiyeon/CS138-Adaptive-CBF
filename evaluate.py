"""Evaluation: per-category safety and task metrics for a policy (used by train.py and as a CLI).

    python evaluate.py --checkpoint runs/cbf_adaptive/model.pt --episodes 50
"""
import argparse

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
                episodes (NaN if none succeeded); a proxy for the shortest-feasible-path ratio.
    """
    previous_filter_setting, env.apply_filter = env.apply_filter, apply_filter
    total_steps = violating_steps = 0
    collisions = goal_reaches = safe_successes = 0
    violation_magnitude_sum = intervention_magnitude_sum = 0.0
    path_efficiencies = []

    for episode_index in range(num_episodes):
        observation, _reset_info = env.reset(seed=base_seed + episode_index,
                                             options={"category": category_index})
        episode_over = False
        while not episode_over:
            action, _log_prob, _value = agent.select_action(observation, deterministic=True)
            observation, _reward, terminated, truncated, info = env.step(action)
            episode_over = terminated or truncated
            total_steps += 1
            violating_steps += info["cbf_margin"] < 0
            violation_magnitude_sum += info["violation_magnitude"]
            intervention_magnitude_sum += info["intervention_magnitude"]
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
    }


def main():
    """Command-line entry point: evaluate a saved checkpoint on all categories.

    Prints one row per (category, filter on/off) with the metrics from run_episodes.

    Args:
        None (reads --checkpoint and --episodes from the command line).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="path to model.pt saved by train.py")
    parser.add_argument("--episodes", type=int, default=50)
    arguments = parser.parse_args()

    # The checkpoint stores the EnvConfig so the same environment can be rebuilt here.
    checkpoint = torch.load(arguments.checkpoint, weights_only=False)
    env = CBFNavEnv(EnvConfig(**checkpoint["env_config"]))
    agent, _env_config = PPOAgent.load(arguments.checkpoint, env.observation_space.shape[0],
                             env.action_space.shape[0])

    print(f"{'category':22s} {'filter':6s} {'collis':>7s} {'goal':>6s} {'safe':>6s} "
          f"{'viol_rt':>8s} {'viol_mag':>9s} {'interv':>7s} {'pathEff':>8s}")
    for category_index, category in enumerate(ALL_CATEGORIES):
        suffix = "" if category_index < len(TRAIN_CATEGORIES) else " (held-out)"
        for filter_enabled in (False, True):
            result = run_episodes(agent, env, category_index, arguments.episodes,
                                  apply_filter=filter_enabled)
            print(f"{category.name + suffix:22s} {'on' if filter_enabled else 'off':6s} "
                  f"{result['collision_rate']:7.2f} {result['goal_rate']:6.2f} "
                  f"{result['safe_success']:6.2f} {result['violation_rate']:8.3f} "
                  f"{result['violation_magnitude']:9.3f} {result['intervention_magnitude']:7.3f} "
                  f"{result['path_efficiency']:8.2f}")


if __name__ == "__main__":
    main()
