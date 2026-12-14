"""Train PPO with optional CBF filtering/reward and a curriculum over environment categories.

Examples (the three settings in the proposal plus baselines):
  python train.py --safety none --curriculum uniform  --out runs/rl
  python train.py --safety cbf  --curriculum uniform  --out runs/cbf
  python train.py --safety cbf  --curriculum fixed    --out runs/cbf_fixed
  python train.py --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
  python train.py --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
  python train.py --space_dim 3 ...                         # 3D spheres
  python train.py --train_categories sparse --curriculum uniform --out runs/sparse_only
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

from evaluate import run_episodes
from src.agent import PPOAgent, PPOConfig, RolloutBuffer
from src.config import ALL_CATEGORIES, TRAIN_CATEGORIES, EnvConfig
from src.curriculum import Curriculum
from src.env import CBFNavEnv

# Metrics averaged over seen / held-out category groups and written to metrics.csv.
LOGGED_METRICS = ("collision_rate", "safe_success", "goal_rate",
                  "violation_rate", "violation_magnitude", "path_efficiency",
                  "episode_return", "value_loss", "cbf_penalty")

# Columns of train_losses.csv (one row per PPO update).
LOSS_LOG_COLUMNS = ("update", "step", "policy_loss", "value_loss", "entropy", "approx_kl",
                    "clip_fraction", "policy_std", "mean_step_reward", "mean_task_reward",
                    "mean_cbf_reward")


def build_argument_parser():
    """Create the command-line parser (also used by run_protocol.py to get default values).

    Args:
        None.

    Returns:
        argparse.ArgumentParser with all training options (see the add_argument calls below).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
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
    parser.add_argument("--rollout_steps", type=int, default=4096)
    parser.add_argument("--eval_every", type=int, default=10, help="evaluate every N PPO updates")
    parser.add_argument("--eval_episodes", type=int, default=10, help="episodes per category per evaluation")
    parser.add_argument("--softmax_beta", type=float, default=3.0, help="curriculum softmax temperature")
    parser.add_argument("--uniform_exploration", type=float, default=0.2,
                        help="curriculum uniform-exploration mass (eta)")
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
                           cbf_reward_weight=arguments.cbf_reward_weight if use_cbf else 0.0)
    train_env = CBFNavEnv(env_config)
    eval_env = CBFNavEnv(env_config)  # separate instance so evaluation never interrupts training

    pool_indices = resolve_training_pool(arguments.train_categories)
    pool_names = [ALL_CATEGORIES[index].name for index in pool_indices]
    heldout_indices = [index for index in range(len(ALL_CATEGORIES)) if index not in pool_indices]
    print(f"training categories: {pool_names} | curriculum: {arguments.curriculum} | safety: {arguments.safety}")

    curriculum = Curriculum(len(pool_indices), mode=arguments.curriculum,
                            softmax_beta=arguments.softmax_beta,
                            uniform_exploration=arguments.uniform_exploration,
                            seed=arguments.seed)
    agent = PPOAgent(train_env.observation_space.shape[0], train_env.action_space.shape[0],
                     PPOConfig())
    discount_gamma = agent.config.discount_gamma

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

    for update_index in range(num_updates):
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
            buffer.add(observation, action, log_prob, reward, terminated or truncated, value_estimate)
            observation = next_observation
            if terminated or truncated:
                recent_episode_outcomes.append((info["safe_success"], info["collided"]))
                next_category = pool_indices[curriculum.sample(update_index / num_updates)]
                observation, _reset_info = train_env.reset(options={"category": next_category})
        total_env_steps += arguments.rollout_steps
        update_stats = agent.update(buffer, agent.estimate_value(observation))

        loss_writer.writerow({"update": update_index + 1, "step": total_env_steps, **update_stats,
                              "mean_step_reward": reward_sum / arguments.rollout_steps,
                              "mean_task_reward": task_reward_sum / arguments.rollout_steps,
                              "mean_cbf_reward": cbf_reward_sum / arguments.rollout_steps})
        loss_file.flush()

        if (update_index + 1) % arguments.eval_every == 0:
            category_results = evaluate_unfiltered_policy(agent, eval_env, arguments.eval_episodes)
            seen_results = [category_results[index] for index in pool_indices]
            heldout_results = [category_results[index] for index in heldout_indices]
            curriculum.update(seen_results)

            log_row = {"step": total_env_steps}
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
                         "total_steps": arguments.total_steps})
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
