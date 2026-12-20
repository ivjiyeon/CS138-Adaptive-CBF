"""Shared training options, observation masks and evaluation helpers."""
import argparse

import numpy as np

from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES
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
    """Create the command-line parser (also used by run_protocol.py to get default values).

    Args:
        None.

    Returns:
        argparse.ArgumentParser with all training options (see the add_argument calls below).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                        help="device for PPO policy inference and optimization (environment stays on CPU)")
    parser.add_argument("--safety", default="cbf", choices=["none", "cbf"],
                        help="'cbf' = CBF filter during training + CBF reward; 'none' = plain RL")
    parser.add_argument("--curriculum", default="adaptive", choices=["uniform", "fixed", "adaptive"])
    parser.add_argument("--train_categories", nargs="+", default=None,
                        help="restrict training to these categories (names from TRAIN_CATEGORIES), "
                             "e.g. '--train_categories sparse'. Default: all training categories. "
                             "The curriculum then samples only from this pool and every category "
                             "outside it counts as held-out in the logs.")
    parser.add_argument("--adaptive_safety", action="store_true",
                        help="policy also outputs a preferred safety margin (Eqs. 12-14)")
    parser.add_argument("--cbf_reward_weight", type=float, default=0.5)
    parser.add_argument("--total_steps", type=int, default=1_000_000)
    parser.add_argument("--init_checkpoint", default=None,
                        help="warm start: load network weights and observation statistics from this model.pt "
                             "(used by run_protocol.py stage 2, which continues the sparse-only policy)")
    parser.add_argument("--rollout_steps", type=int, default=4096)
    parser.add_argument("--eval_every", type=int, default=10, help="evaluate every N PPO updates")
    parser.add_argument("--eval_episodes", type=int, default=10, help="episodes per category per evaluation")
    parser.add_argument("--softmax_beta", type=float, default=1.0, help="curriculum softmax temperature")
    parser.add_argument("--min_category_probability", type=float, default=0.10,
                        help="hard floor of every category's sampling probability (adaptive curriculum)")
    parser.add_argument("--progress_weight", type=float, default=1.0,
                        help="weight of the learning-progress term of the adaptive curriculum")
    parser.add_argument("--probability_smoothing", type=float, default=0.5,
                        help="fraction of the old sampling probabilities kept at each curriculum update")
    parser.add_argument("--min_episodes_for_estimate", type=int, default=5,
                        help="training episodes per category needed before their statistics replace the "
                             "last periodic-evaluation estimate in the curriculum")
    parser.add_argument("--entropy_coef", type=float, default=0.005, help="PPO entropy bonus")
    parser.add_argument("--target_kl", type=float, default=0.03,
                        help="stop PPO epochs early once the epoch KL exceeds 1.5x this value")
    parser.add_argument("--no_lr_anneal", action="store_true", help="keep the learning rate constant")
    parser.add_argument("--filter_imitation_coef", type=float, default=0.5,
                        help="weight of the auxiliary loss pulling the policy mean toward the action the "
                             "CBF filter executed (0 = off). Gives the 'direct corrective supervision' of the "
                             "CBF-RL paper; without it the policy never feels the filter's corrections and "
                             "becomes filter-dependent (see archive/docs/CHANGES.md)")
    parser.add_argument("--obstacle_count_scale", type=float, default=None,
                        help="multiplier of every category's obstacle count (default: 1.0 in 2D, 3.0 in 3D "
                             "so that the 3D task is not trivially easier than the 2D one)")
    parser.add_argument("--stall_penalty_weight", type=float, default=0.02,
                        help="per-step penalty when the executed speed is below 30%% of max_speed")
    parser.add_argument("--observation_mask", default="auto", choices=["auto", "none"],
                        help="'auto' hides obstacle slots beyond the largest obstacle count in the "
                             "training pool (they never vary during training, see src/agent.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/default", help="output directory")
    return parser


def parse_arguments():
    """Parse command-line options.

    Args:
        None (reads sys.argv).

    Returns:
        argparse.Namespace with all training options.
    """
    return build_argument_parser().parse_args()


def resolve_training_pool(category_names):
    """Convert category names to indices into ALL_CATEGORIES.

    Args:
        category_names: list[str] or None. Names to train on; None means all TRAIN_CATEGORIES.
            Held-out categories are rejected because they are reserved for evaluation.

    Returns:
        list[int]. Indices into ALL_CATEGORIES, in the order given.
    """
    train_names = [category.name for category in TRAIN_CATEGORIES]
    if not category_names:
        category_names = train_names
    all_names = [category.name for category in ALL_CATEGORIES]
    for name in category_names:
        if name not in train_names:
            raise SystemExit(f"Cannot train on '{name}'. Choose from {train_names} "
                             f"(held-out categories are reserved for evaluation).")
    return [all_names.index(name) for name in category_names]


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
