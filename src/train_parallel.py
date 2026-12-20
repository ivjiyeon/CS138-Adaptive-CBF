"""Train PPO on MANY parallel environments (CPU, NumPy-batched) with the paper-matched CBF-RL setup.

This is the parallel counterpart of train.py. It writes the same files (model.pt, metrics.csv, train_losses.csv),
so evaluate.py, run_protocol-style reports and src/plotting.py work unchanged.

Differences to train.py:
  * `--num_envs` environments are stepped together (src/vector_env.py); one PPO update uses
    num_envs * rollout_horizon samples (default 256 * 32 = 8192).
  * `--reward_preset paper` (default) uses the reward balance of CBF-RL Table II, walls as barriers, random
    start/goal and NO filter-imitation loss; `--reward_preset project` keeps the original project settings.
  * `--curriculum learnability` adds the continuous learnability curriculum (src/continuous_curriculum.py).

Examples:
    python -m src.train_parallel --safety cbf --curriculum uniform  --out runs/par/cbf
    python -m src.train_parallel --safety cbf --curriculum adaptive --out runs/par/cbf_adaptive
    python -m src.train_parallel --safety cbf --curriculum learnability --out runs/par/cbf_learnability
    python -m src.train_parallel --safety none --curriculum uniform --out runs/par/rl --num_envs 1024
"""
import csv
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from src.agent import PPOAgent
from src.config import ALL_CATEGORIES, Category, EnvConfig, PPOConfig, paper_matched_env_config
from src.continuous_curriculum import DifficultyAnchors, LearnabilityCurriculum
from src.curriculum import CategoryStatistics, Curriculum
from src.env import CBFNavEnv
from src.vector_env import VectorizedCBFNavEnv
from src.train import (LOGGED_METRICS, LOSS_LOG_COLUMNS, build_argument_parser, build_observation_mask,
                   evaluate_unfiltered_policy, mean_metric, resolve_training_pool)

# Ends of the continuous difficulty axis of --curriculum learnability. Adjust them to your pool; keep the hard end
# feasible (check with diagnose_task_pool.py).
DEFAULT_DIFFICULTY_ANCHORS = DifficultyAnchors(
    easiest=Category("easiest", 2, (0.4, 0.8), 0.00),
    hardest=Category("hardest", 9, (0.8, 1.4), 0.30))


def build_parallel_argument_parser():
    """Extend train.build_argument_parser() with the parallel / preset options.

    Args:
        None.

    Returns:
        argparse.ArgumentParser with all train.py options plus --num_envs, --rollout_horizon, --reward_preset,
        --minibatch_size and the extra curriculum choice "learnability". --filter_imitation_coef defaults to
        None here (resolved from the preset: 0.0 for 'paper', 0.5 for 'project').
    """
    parser = build_argument_parser()
    parser.add_argument("--num_envs", type=int, default=256, help="number of parallel environments")
    parser.add_argument("--rollout_horizon", type=int, default=32,
                        help="steps per environment per PPO update (batch = num_envs * rollout_horizon)")
    parser.add_argument("--reward_preset", choices=["paper", "project"], default="paper",
                        help="'paper' = CBF-RL Table II reward balance, walls, random start/goal, no imitation loss; "
                             "'project' = the original project settings of train.py")
    parser.add_argument("--step_reward", type=float, default=None,
                        help="override the per-step reward of the preset (paper: +0.01 'alive'; project: -0.01)")
    parser.add_argument("--goal_bonus", type=float, default=None,
                        help="override the goal reward of the preset (paper: 1.0; project: 10.0)")
    parser.add_argument("--minibatch_size", type=int, default=1024, help="PPO minibatch size")
    parser.add_argument("--policy_memory", action="store_true")
    parser.add_argument("--structured_fraction", type=float, default=0.)
    parser.add_argument("--matched_pool", action="store_true", help="Uniform continuous control for learnability")
    parser.add_argument("--learnability_bins", type=int, default=10, help="difficulty bins of --curriculum learnability")
    parser.add_argument("--learnability_uniform_mix", type=float, default=0.2,
                        help="share of uniformly sampled difficulties of --curriculum learnability")
    for action in parser._actions:
        if action.dest == "curriculum":
            action.choices = ["uniform", "fixed", "adaptive", "learnability"]
        if action.dest == "filter_imitation_coef":
            action.default = None
    parser.set_defaults(total_steps=2_000_000)
    return parser


def build_environment_config(arguments):
    """Create the EnvConfig of this run from the command line.

    Args:
        arguments: argparse.Namespace from build_parallel_argument_parser().

    Returns:
        EnvConfig. 'paper' preset -> paper_matched_env_config(...); 'project' -> EnvConfig(...) as in train.py.
        In both cases safety=none switches the filter and the CBF reward off, and --step_reward / --goal_bonus
        (if given) override the preset values.
    """
    use_cbf = arguments.safety == "cbf"
    obstacle_count_scale = (arguments.obstacle_count_scale if arguments.obstacle_count_scale is not None
                            else (3.0 if arguments.space_dim == 3 else 1.0))
    shared_options = dict(policy_memory=arguments.policy_memory, space_dim=arguments.space_dim, adaptive_safety=arguments.adaptive_safety,
                          apply_filter=use_cbf, obstacle_count_scale=obstacle_count_scale)
    for option_name in ("step_reward", "goal_bonus"):
        if getattr(arguments, option_name) is not None:
            shared_options[option_name] = getattr(arguments, option_name)
    if arguments.reward_preset == "paper":
        overrides = dict(shared_options)
        if not use_cbf:
            overrides["cbf_reward_weight"] = 0.0
        return paper_matched_env_config(**overrides)
    return EnvConfig(cbf_reward_weight=arguments.cbf_reward_weight if use_cbf else 0.0,
                     stall_penalty_weight=arguments.stall_penalty_weight, **shared_options)


def main():
    """Command-line entry point: parse options and run train_parallel().

    Args:
        None (reads sys.argv).

    Returns:
        None.
    """
    train_parallel(build_parallel_argument_parser().parse_args())


def train_parallel(arguments):
    """Collect rollouts from parallel environments, update PPO, log losses, evaluate, adapt the curriculum.

    Every PPO update appends one row to <out>/train_losses.csv; every `eval_every` updates the UNFILTERED policy is
    evaluated on all categories (single evaluation environment, fixed layouts) and a row is appended to
    <out>/metrics.csv. The final model is saved to <out>/model.pt.

    Args:
        arguments: argparse.Namespace from build_parallel_argument_parser().

    Returns:
        dict with "agent" (trained PPOAgent), "env_config" (EnvConfig) and "out" (output folder).
    """
    os.makedirs(arguments.out, exist_ok=True)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    env_config = build_environment_config(arguments)
    imitation_coef = (arguments.filter_imitation_coef if arguments.filter_imitation_coef is not None
                      else (0.0 if arguments.reward_preset == "paper" else 0.5))

    pool_indices = resolve_training_pool(arguments.train_categories)
    pool_names = [ALL_CATEGORIES[index].name for index in pool_indices]
    heldout_indices = [index for index in range(len(ALL_CATEGORIES)) if index not in pool_indices]
    if not 0 <= arguments.structured_fraction <= 1:
        raise ValueError("structured_fraction must be between 0 and 1")
    if arguments.matched_pool and arguments.curriculum not in ("uniform", "learnability"):
        raise ValueError("Matched pool requires uniform or learnability")
    use_learnability = arguments.curriculum == "learnability" or arguments.matched_pool
    print(f"training categories: {pool_names} | curriculum: {arguments.curriculum} | safety: {arguments.safety} | "
          f"preset: {arguments.reward_preset} | num_envs: {arguments.num_envs}", flush=True)

    discrete_curriculum = Curriculum(
        len(pool_indices), mode="uniform" if use_learnability else arguments.curriculum,
        softmax_beta=arguments.softmax_beta, min_probability_per_category=arguments.min_category_probability,
        progress_weight=arguments.progress_weight, probability_smoothing=arguments.probability_smoothing,
        seed=arguments.seed)
    learnability_curriculum = LearnabilityCurriculum(
        DEFAULT_DIFFICULTY_ANCHORS, num_bins=arguments.learnability_bins,
        uniform_mix=1. if arguments.curriculum == "uniform" else arguments.learnability_uniform_mix, seed=arguments.seed)
    category_statistics = CategoryStatistics(len(pool_indices))
    latest_category_metrics = [None] * len(pool_indices)

    num_updates = arguments.total_steps // (arguments.num_envs * arguments.rollout_horizon)
    training_progress = {"fraction": 0.0}   # read by the category sampler, advanced after every update

    def sample_category(env_index):
        """Category sampler of the vector environment (called for every new episode).

        Args:
            env_index: int. Sub-environment starting a new episode (unused).

        Returns:
            (Category, label): label = pool position (discrete curricula) or difficulty (learnability).
        """
        if use_learnability:
            difficulty = learnability_curriculum.sample_difficulty()
            return learnability_curriculum.category_for(difficulty), difficulty
        pool_position = discrete_curriculum.sample(training_progress["fraction"])
        return ALL_CATEGORIES[pool_indices[pool_position]], pool_position

    candidate_categories = [ALL_CATEGORIES[index] for index in pool_indices]
    if use_learnability:
        candidate_categories += [DEFAULT_DIFFICULTY_ANCHORS.easiest, DEFAULT_DIFFICULTY_ANCHORS.hardest]
    vector_env = VectorizedCBFNavEnv(
        env_config, num_envs=arguments.num_envs, categories=candidate_categories,
        max_obstacles=max(env_config.obstacle_count(category) for category in candidate_categories),
        category_sampler=sample_category, seed=arguments.seed)
    if arguments.structured_fraction and arguments.space_dim != 2:
        raise ValueError("Structured tasks require 2D. Set --structured_fraction 0 for 3D.")
    if arguments.structured_fraction:
        vector_env.structured_fraction = arguments.structured_fraction
        vector_env.reset_all()
    family_counts = dict(random=0, gate=0, detour=0, trap=0)
    evaluation_env = CBFNavEnv(env_config)

    agent = PPOAgent(vector_env.observation_dim, vector_env.action_dim,
                     PPOConfig(entropy_coef=arguments.entropy_coef, target_kl=arguments.target_kl,
                               filter_imitation_coef=imitation_coef, minibatch_size=arguments.minibatch_size),
                     device=arguments.device)
    device_name = (f"{agent.device} ({torch.cuda.get_device_name(agent.device)})"
                   if agent.device.type == "cuda" else str(agent.device))
    print(f"PPO device: {device_name}", flush=True)
    if arguments.observation_mask == "auto":
        largest_obstacle_count = max(env_config.obstacle_count(category) for category in candidate_categories)
        agent.set_observation_mask(build_observation_mask(
            env_config, min(largest_obstacle_count, env_config.num_observed_obstacles)))
    if arguments.init_checkpoint:
        agent.initialize_from_checkpoint(arguments.init_checkpoint)
        print(f"warm start from {arguments.init_checkpoint}", flush=True)
    discount_gamma = agent.config.discount_gamma
    base_learning_rate = agent.config.learning_rate
    bootstrap_time_limit = env_config.timeout_penalty == 0.0   # a penalized timeout is treated as terminal

    horizon, num_envs = arguments.rollout_horizon, arguments.num_envs
    metrics_file = open(os.path.join(arguments.out, "metrics.csv"), "w", newline="")
    metrics_writer = None
    loss_file = open(os.path.join(arguments.out, "train_losses.csv"), "w", newline="")
    loss_writer = csv.DictWriter(loss_file, fieldnames=list(LOSS_LOG_COLUMNS))
    loss_writer.writeheader()
    total_env_steps = 0
    recent_episode_outcomes = []
    begin_time = time.time()

    for update_index in range(num_updates):
        if not arguments.no_lr_anneal:
            agent.set_learning_rate(base_learning_rate * (1.0 - update_index / num_updates))
        training_progress["fraction"] = update_index / num_updates
        observation_buffer = np.zeros((horizon, num_envs, vector_env.observation_dim))
        action_buffer = np.zeros((horizon, num_envs, vector_env.action_dim))
        executed_action_buffer = np.zeros_like(action_buffer)
        log_prob_buffer = np.zeros((horizon, num_envs))
        reward_buffer = np.zeros((horizon, num_envs))
        done_buffer = np.zeros((horizon, num_envs))
        value_buffer = np.zeros((horizon, num_envs))
        reward_sum = task_reward_sum = cbf_reward_sum = 0.0

        for step_index in range(horizon):
            observations = vector_env.observations.copy()
            actions, log_probs, values = agent.select_actions(observations)
            _next_observations, rewards, terminated, truncated, info = vector_env.step(actions)
            reward_sum += float(rewards.sum())
            task_reward_sum += float(info["task_reward"].sum())
            cbf_reward_sum += float(info["cbf_reward"].sum())
            learner_rewards = rewards.copy()
            if bootstrap_time_limit:
                timed_out_rows = np.flatnonzero(truncated & ~terminated)
                if len(timed_out_rows):
                    learner_rewards[timed_out_rows] += discount_gamma * agent.estimate_values(
                        info["terminal_observations"][timed_out_rows])
            observation_buffer[step_index], action_buffer[step_index] = observations, actions
            executed_action_buffer[step_index] = info["executed_action"]
            log_prob_buffer[step_index], reward_buffer[step_index] = log_probs, learner_rewards
            done_buffer[step_index], value_buffer[step_index] = (terminated | truncated).astype(float), values
            for episode in info["finished_episodes"]:
                family_counts[episode["family"]] += 1
                recent_episode_outcomes.append((episode["safe_success"], float(episode["collided"])))
                if use_learnability:
                    learnability_curriculum.record_episode(episode["label"], episode["safe_success"])
                else:
                    category_statistics.record_episode(episode["label"], {
                        key: episode[key] for key in ("violation_rate", "violation_magnitude",
                                                      "intervention_magnitude", "safe_success")})
        total_env_steps += horizon * num_envs
        update_stats = agent.update_parallel(
            observation_buffer, action_buffer, log_prob_buffer, reward_buffer, done_buffer, value_buffer,
            executed_action_buffer, agent.estimate_values(vector_env.observations))

        if not use_learnability:
            for pool_position in range(len(pool_indices)):
                if category_statistics.num_episodes(pool_position) >= arguments.min_episodes_for_estimate:
                    latest_category_metrics[pool_position] = category_statistics.summary(pool_position)
            if all(metrics is not None for metrics in latest_category_metrics):
                discrete_curriculum.update(latest_category_metrics,
                                           training_progress=(update_index + 1) / num_updates)

        samples_this_update = horizon * num_envs
        loss_writer.writerow({"update": update_index + 1, "step": total_env_steps, **update_stats,
                              "learning_rate": agent.optimizer.param_groups[0]["lr"],
                              "mean_step_reward": reward_sum / samples_this_update,
                              "mean_task_reward": task_reward_sum / samples_this_update,
                              "mean_cbf_reward": cbf_reward_sum / samples_this_update})
        loss_file.flush()

        if (update_index + 1) % arguments.eval_every == 0:
            category_results = evaluate_unfiltered_policy(agent, evaluation_env, arguments.eval_episodes)
            seen_results = [category_results[index] for index in pool_indices]
            heldout_results = [category_results[index] for index in heldout_indices]
            for pool_position, metrics in enumerate(seen_results):
                if latest_category_metrics[pool_position] is None:
                    latest_category_metrics[pool_position] = metrics

            log_row = {"step": total_env_steps}
            if arguments.curriculum == "adaptive":
                log_row["adaptive_focus_size"] = discrete_curriculum.focus_size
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
            log_row.update({f"completed_{key}": value for key, value in family_counts.items()})
            if use_learnability:
                for bin_index, probability in enumerate(learnability_curriculum.bin_probabilities()):
                    log_row[f"estimated_success_bin{bin_index}"] = learnability_curriculum.estimated_success_rates()[bin_index]
                    log_row[f"sampling_prob_difficulty_bin{bin_index}"] = float(probability)
            else:
                for pool_position, category_name in enumerate(pool_names):
                    log_row[f"sampling_prob_{category_name}"] = float(
                        discrete_curriculum.sampling_probabilities[pool_position])
            recent_episode_outcomes = []
            if metrics_writer is None:
                metrics_writer = csv.DictWriter(metrics_file, fieldnames=list(log_row))
                metrics_writer.writeheader()
            metrics_writer.writerow(log_row)
            metrics_file.flush()
            steps_per_second = total_env_steps / (time.time() - begin_time)
            print(f"[{total_env_steps:>9d}] {steps_per_second:7.0f} steps/s | seen: safe={log_row['seen_safe_success']:.2f} "
                  f"viol={log_row['seen_violation_rate']:.3f} | not-trained-on: safe={log_row['heldout_safe_success']:.2f} "
                  f"| value_loss={update_stats['value_loss']:.3f}", flush=True)

    agent.save(os.path.join(arguments.out, "model.pt"), env_config=asdict(env_config),
               metadata={"structured_fraction": arguments.structured_fraction, "matched_pool": arguments.matched_pool,
                         "train_categories": pool_names, "curriculum": arguments.curriculum,
                         "safety": arguments.safety, "seed": arguments.seed,
                         "total_steps": arguments.total_steps, "num_envs": num_envs,
                         "reward_preset": arguments.reward_preset,
                         "filter_imitation_coef": imitation_coef,
                         "init_checkpoint": arguments.init_checkpoint,
                         "observation_mask": agent.observation_mask.tolist()})
    metrics_file.close()
    loss_file.close()
    return {"agent": agent, "env_config": env_config, "out": arguments.out}


if __name__ == "__main__":
    main()
