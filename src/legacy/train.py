"""Train PPO with optional CBF filtering/reward and a curriculum over environment categories.

Examples (the three settings in the proposal plus baselines):
  python -m src.legacy.train --safety none --curriculum uniform  --out runs/rl
  python -m src.legacy.train --safety cbf  --curriculum uniform  --out runs/cbf
  python -m src.legacy.train --safety cbf  --curriculum fixed    --out runs/cbf_fixed
  python -m src.legacy.train --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
  python -m src.legacy.train --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
  python -m src.legacy.train --space_dim 3 ...                         # 3D spheres
  python -m src.legacy.train --train_categories sparse --curriculum uniform --out runs/sparse_only
                                                            # train ONLY on the sparse category

Outputs in --out:
  model.pt          weights, observation statistics, env config, trained category names
  metrics.csv       every --eval_every updates: evaluation of the UNFILTERED policy on all
                    categories (seen = trained on, heldout = never trained on), curriculum probabilities
  train_losses.csv  every PPO update: policy / value loss, entropy, KL, clip fraction, rewards
"""
import csv
import os
from dataclasses import asdict

import numpy as np
import torch

from src.agent import PPOAgent, RolloutBuffer
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig, PPOConfig
from src.curricula.curriculum import CategoryStatistics, Curriculum
from src.env import CBFNavEnv

from src.training_common import (LOGGED_METRICS, LOSS_LOG_COLUMNS, build_argument_parser,
                                 build_observation_mask, evaluate_unfiltered_policy,
                                 mean_metric, parse_arguments, resolve_training_pool)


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
