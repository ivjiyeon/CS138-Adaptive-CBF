"""Shared training options, observation masks and evaluation helpers."""
import argparse

import numpy as np

from src.config import ALL_CATEGORIES
from src.evaluate import run_episodes

# Metrics averaged over seen / held-out category groups and written to metrics.csv.
LOGGED_METRICS = ("collision_rate", "safe_success", "goal_rate", "timeout_rate",
                  "violation_rate", "violation_magnitude", "path_efficiency",
                  "episode_return", "value_loss", "cbf_penalty")

# Columns of train_losses.csv (one row per PPO update).
LOSS_LOG_COLUMNS = ("update", "step", "policy_loss", "value_loss", "entropy", "approx_kl",
                    "clip_fraction", "policy_std", "epochs_run", "learning_rate",
                    "mean_step_reward", "mean_task_reward", "mean_cbf_reward")


def build_argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                        help="device for PPO policy inference and optimization (environment stays on CPU)")
    parser.add_argument("--curriculum", default="adaptive", choices=["uniform", "fixed", "adaptive"])
    parser.add_argument("--cbf_reward_weight", type=float, default=0.5)
    parser.add_argument("--total_steps", type=int, default=1_000_000)
    parser.add_argument("--eval_every", type=int, default=10, help="evaluate every N PPO updates")
    parser.add_argument("--eval_episodes", type=int, default=10, help="episodes per category per evaluation")
    parser.add_argument("--softmax_beta", type=float, default=3.0, help="within-tier softmax coefficient")
    parser.add_argument("--entropy_coef", type=float, default=0.005, help="PPO entropy bonus")
    parser.add_argument("--target_kl", type=float, default=0.03,
                        help="stop PPO epochs early once the epoch KL exceeds 1.5x this value")
    parser.add_argument("--no_lr_anneal", action="store_true", help="keep the learning rate constant")
    parser.add_argument("--filter_imitation_coef", type=float, default=0.5,
                        help="weight of the auxiliary loss pulling the policy mean toward the action the "
                             "CBF filter executed (0 = off). Gives the 'direct corrective supervision' of the "
                             "CBF-RL paper; without it the policy never feels the filter's corrections and "
                             "becomes filter-dependent")
    parser.add_argument("--observation_mask", default="auto", choices=["auto", "none"],
                        help="'auto' hides obstacle slots beyond the largest obstacle count in the "
                             "training pool (they never vary during training, see src/agent.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/default", help="output directory")
    return parser


def build_observation_mask(env_config, observed_obstacle_slots):
    """Observation mask that keeps the goal entries and the first `observed_obstacle_slots` obstacle slots.

    Args:
        env_config: EnvConfig. Gives space_dim and num_observed_obstacles.
        observed_obstacle_slots: int. Number of nearest-obstacle slots to keep visible.

    Returns:
        np.ndarray, shape (observation_dim,), entries 1.0 (visible) or 0.0 (hidden).
    """
    entries_per_slot = env_config.space_dim + 2
    mask = np.ones(env_config.space_dim + env_config.num_observed_obstacles * entries_per_slot)
    first_hidden = env_config.space_dim + observed_obstacle_slots * entries_per_slot
    mask[first_hidden:] = 0.0
    if env_config.policy_memory:
        mask = np.r_[mask, np.ones(env_config.space_dim)]
    return mask


def evaluate_unfiltered_policy(agent, eval_env, episodes_per_category):
    """Evaluate the UNFILTERED policy on every category (training and held-out).

    Args:
        agent: PPOAgent to evaluate.
        eval_env: CBFNavEnv dedicated to evaluation (never the training env).
        episodes_per_category: int. Episodes per category.

    Returns:
        list of metric dicts (see evaluate.run_episodes), ordered like ALL_CATEGORIES.
    """
    return [run_episodes(agent, eval_env, category_index, episodes_per_category, apply_filter=False)
            for category_index in range(len(ALL_CATEGORIES))]


def mean_metric(metric_dicts, metric_name):
    """Args:
        metric_dicts: list of metric dicts.
        metric_name: str. Key to average.

    Returns:
        float. NaN-ignoring mean of that metric across the dicts (NaN if all are NaN or the
        list is empty).
    """
    values = np.array([metrics[metric_name] for metrics in metric_dicts], dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return float("nan")
    return float(np.nanmean(values))
