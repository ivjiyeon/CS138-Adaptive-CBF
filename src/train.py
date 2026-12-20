"""Train PPO with optional CBF filtering/reward and a curriculum over environment categories.

Examples (the three settings in the proposal plus baselines):
  python -m src.train --safety none --curriculum uniform  --out runs/rl
  python -m src.train --safety cbf  --curriculum uniform  --out runs/cbf
  python -m src.train --safety cbf  --curriculum fixed    --out runs/cbf_fixed
  python -m src.train --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
  python -m src.train --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
  python -m src.train --space_dim 3 ...                         # 3D spheres
  python -m src.train --train_categories sparse --curriculum uniform --out runs/sparse_only
                                                            # train ONLY on the sparse category

Outputs in --out:
  model.pt          weights, observation statistics, env config, trained category names
  metrics.csv       every --eval_every updates: evaluation of the UNFILTERED policy on all
                    categories (seen = trained on, heldout = never trained on), curriculum probabilities
  train_losses.csv  every PPO update: policy / value loss, entropy, KL, clip fraction, rewards
"""
import argparse
import csv
import os
from dataclasses import asdict

import numpy as np
import torch

from src.evaluate import run_episodes
from src.agent import PPOAgent, RolloutBuffer
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig, PPOConfig
from src.curriculum import CategoryStatistics, Curriculum
from src.env import CBFNavEnv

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
                             "becomes filter-dependent (see CHANGES.md)")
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


def train(arguments):
    """Run training: collect rollouts, update PPO, log losses, periodically evaluate, adapt the curriculum.

    Every PPO update appends one row to <out>/train_losses.csv. Every `eval_every` updates the
    unfiltered policy is evaluated on all categories; the metrics of the categories in the
    training pool feed the curriculum (Eqs. 6-11), and all metrics plus the current sampling
    probabilities are appended to <out>/metrics.csv. The final model is saved to <out>/model.pt.

    Args:
        arguments: argparse.Namespace (or any object) with the attributes defined in
            build_argument_parser().

    Returns:
        dict with "agent" (the trained PPOAgent), "env_config" (EnvConfig) and "out" (output folder).
    """
    os.makedirs(arguments.out, exist_ok=True)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)

    use_cbf = arguments.safety == "cbf"
    env_config = EnvConfig(space_dim=arguments.space_dim,
                           adaptive_safety=arguments.adaptive_safety,
                           apply_filter=use_cbf,
                           cbf_reward_weight=arguments.cbf_reward_weight if use_cbf else 0.0,
                           stall_penalty_weight=arguments.stall_penalty_weight,
                           obstacle_count_scale=(arguments.obstacle_count_scale
                                                 if arguments.obstacle_count_scale is not None
                                                 else (3.0 if arguments.space_dim == 3 else 1.0)))
    train_env = CBFNavEnv(env_config)
    eval_env = CBFNavEnv(env_config)  # separate instance so evaluation never interrupts training

    pool_indices = resolve_training_pool(arguments.train_categories)
    pool_names = [ALL_CATEGORIES[index].name for index in pool_indices]
    heldout_indices = [index for index in range(len(ALL_CATEGORIES)) if index not in pool_indices]
    print(f"training categories: {pool_names} | curriculum: {arguments.curriculum} | safety: {arguments.safety}")

    curriculum = Curriculum(len(pool_indices), mode=arguments.curriculum,
                            softmax_beta=arguments.softmax_beta,
                            min_probability_per_category=arguments.min_category_probability,
                            progress_weight=arguments.progress_weight,
                            probability_smoothing=arguments.probability_smoothing,
                            seed=arguments.seed)
    category_statistics = CategoryStatistics(len(pool_indices))
    latest_category_metrics = [None] * len(pool_indices)  # newest estimate per pool category
    agent = PPOAgent(train_env.observation_space.shape[0], train_env.action_space.shape[0],
                     PPOConfig(entropy_coef=arguments.entropy_coef, target_kl=arguments.target_kl,
                               filter_imitation_coef=arguments.filter_imitation_coef),
                     device=arguments.device)
    device_name = (f"{agent.device} ({torch.cuda.get_device_name(agent.device)})"
                   if agent.device.type == "cuda" else str(agent.device))
    print(f"PPO device: {device_name}", flush=True)
    if arguments.observation_mask == "auto":
        largest_obstacle_count = max(env_config.obstacle_count(ALL_CATEGORIES[index]) for index in pool_indices)
        agent.set_observation_mask(build_observation_mask(
            env_config, min(largest_obstacle_count, env_config.num_observed_obstacles)))
    if arguments.init_checkpoint:
        agent.initialize_from_checkpoint(arguments.init_checkpoint)
        print(f"warm start from {arguments.init_checkpoint}", flush=True)
    discount_gamma = agent.config.discount_gamma
    base_learning_rate = agent.config.learning_rate

    num_updates = arguments.total_steps // arguments.rollout_steps
    first_category = pool_indices[curriculum.sample(0.0)]
    observation, _reset_info = train_env.reset(seed=arguments.seed, options={"category": first_category})
    metrics_file = open(os.path.join(arguments.out, "metrics.csv"), "w", newline="")
    metrics_writer = None
    loss_file = open(os.path.join(arguments.out, "train_losses.csv"), "w", newline="")
    loss_writer = csv.DictWriter(loss_file, fieldnames=list(LOSS_LOG_COLUMNS))
    loss_writer.writeheader()
    total_env_steps = 0
    recent_episode_outcomes = []  # (safe_success, collided) of training episodes since last log
    current_episode = {"steps": 0, "violating_steps": 0, "violation_magnitude": 0.0,
                       "intervention_magnitude": 0.0}
    current_category_position = pool_indices.index(first_category)

    for update_index in range(num_updates):
        if not arguments.no_lr_anneal:
            agent.set_learning_rate(base_learning_rate * (1.0 - update_index / num_updates))
        buffer = RolloutBuffer()
        reward_sum = task_reward_sum = cbf_reward_sum = 0.0
        for _rollout_step in range(arguments.rollout_steps):
            action, log_prob, value_estimate = agent.select_action(observation)
            next_observation, reward, terminated, truncated, info = train_env.step(action)
            reward_sum += reward
            task_reward_sum += info["task_reward"]
            cbf_reward_sum += info["cbf_reward"]
            if truncated and not terminated:
                # Time-limit truncation is not a real terminal state: bootstrap from the critic.
                reward += discount_gamma * agent.estimate_value(next_observation)
            buffer.add(observation, action, log_prob, reward, terminated or truncated, value_estimate,
                       executed_action=info["executed_action"])
            observation = next_observation
            current_episode["steps"] += 1
            current_episode["violating_steps"] += info["cbf_margin"] < 0
            current_episode["violation_magnitude"] += info["violation_magnitude"]
            current_episode["intervention_magnitude"] += info["intervention_magnitude"]
            if terminated or truncated:
                recent_episode_outcomes.append((info["safe_success"], info["collided"]))
                episode_steps = max(current_episode["steps"], 1)
                category_statistics.record_episode(current_category_position, {
                    "violation_rate": current_episode["violating_steps"] / episode_steps,
                    "violation_magnitude": current_episode["violation_magnitude"] / episode_steps,
                    "intervention_magnitude": current_episode["intervention_magnitude"] / episode_steps,
                    "safe_success": float(info["safe_success"])})
                current_episode = {"steps": 0, "violating_steps": 0, "violation_magnitude": 0.0,
                                   "intervention_magnitude": 0.0}
                current_category_position = curriculum.sample(update_index / num_updates)
                observation, _reset_info = train_env.reset(
                    options={"category": pool_indices[current_category_position]})
        total_env_steps += arguments.rollout_steps
        update_stats = agent.update(buffer, agent.estimate_value(observation))

        # Curriculum: refresh every update from the free training-episode statistics; categories
        # with too few recent episodes keep their last periodic-evaluation estimate.
        for pool_position in range(len(pool_indices)):
            if category_statistics.num_episodes(pool_position) >= arguments.min_episodes_for_estimate:
                latest_category_metrics[pool_position] = category_statistics.summary(pool_position)
        if all(metrics is not None for metrics in latest_category_metrics):
            curriculum.update(latest_category_metrics, training_progress=(update_index + 1) / num_updates)

        loss_writer.writerow({"update": update_index + 1, "step": total_env_steps, **update_stats,
                              "learning_rate": agent.optimizer.param_groups[0]["lr"],
                              "mean_step_reward": reward_sum / arguments.rollout_steps,
                              "mean_task_reward": task_reward_sum / arguments.rollout_steps,
                              "mean_cbf_reward": cbf_reward_sum / arguments.rollout_steps})
        loss_file.flush()

        if (update_index + 1) % arguments.eval_every == 0:
            category_results = evaluate_unfiltered_policy(agent, eval_env, arguments.eval_episodes)
            seen_results = [category_results[index] for index in pool_indices]
            heldout_results = [category_results[index] for index in heldout_indices]
            for pool_position, metrics in enumerate(seen_results):  # fallback for starved categories
                if category_statistics.num_episodes(pool_position) < arguments.min_episodes_for_estimate:
                    latest_category_metrics[pool_position] = metrics

            log_row = {"step": total_env_steps}
            if arguments.curriculum == "adaptive":
                log_row["adaptive_focus_size"] = curriculum.focus_size
            if recent_episode_outcomes:
                log_row["train_episode_safe_success"] = float(np.mean([outcome[0] for outcome in recent_episode_outcomes]))
                log_row["train_episode_collision"] = float(np.mean([outcome[1] for outcome in recent_episode_outcomes]))
            else:
                log_row["train_episode_safe_success"] = log_row["train_episode_collision"] = float("nan")
            for group_name, group_results in (("seen", seen_results), ("heldout", heldout_results)):
                for metric_name in LOGGED_METRICS:
                    log_row[f"{group_name}_{metric_name}"] = mean_metric(group_results, metric_name)
            for category_index, category in enumerate(ALL_CATEGORIES):
                log_row[f"violation_rate_{category.name}"] = category_results[category_index]["violation_rate"]
                log_row[f"safe_success_{category.name}"] = category_results[category_index]["safe_success"]
            for pool_position, category_name in enumerate(pool_names):
                log_row[f"sampling_prob_{category_name}"] = float(curriculum.sampling_probabilities[pool_position])
            recent_episode_outcomes = []

            if metrics_writer is None:
                metrics_writer = csv.DictWriter(metrics_file, fieldnames=list(log_row))
                metrics_writer.writeheader()
            metrics_writer.writerow(log_row)
            metrics_file.flush()
            print(f"[{total_env_steps:>9d}] seen: safe={log_row['seen_safe_success']:.2f} "
                  f"viol={log_row['seen_violation_rate']:.3f} | "
                  f"not-trained-on: safe={log_row['heldout_safe_success']:.2f} "
                  f"viol={log_row['heldout_violation_rate']:.3f} | "
                  f"value_loss={update_stats['value_loss']:.2f} | "
                  f"probs={np.round(curriculum.sampling_probabilities, 2)}")

    agent.save(os.path.join(arguments.out, "model.pt"), env_config=asdict(env_config),
               metadata={"train_categories": pool_names, "curriculum": arguments.curriculum,
                         "safety": arguments.safety, "seed": arguments.seed,
                         "total_steps": arguments.total_steps,
                         "init_checkpoint": arguments.init_checkpoint,
                         "observation_mask": agent.observation_mask.tolist()})
    metrics_file.close()
    loss_file.close()
    return {"agent": agent, "env_config": env_config, "out": arguments.out}


def main():
    """Command-line entry point: parse the options and run train().

    Args:
        None (options come from parse_arguments()).

    Returns:
        None.
    """
    train(parse_arguments())


if __name__ == "__main__":
    main()
