"""Train PPO with optional CBF filtering/reward and a curriculum over environment categories.

Examples (the settings in the proposal plus baselines and controls):
  python train.py --safety none --curriculum uniform  --out runs/rl
  python train.py --safety cbf  --curriculum uniform  --out runs/cbf
  python train.py --safety cbf  --curriculum fixed    --out runs/cbf_fixed
  python train.py --safety cbf  --curriculum adaptive --out runs/cbf_adaptive
  python train.py --safety cbf  --curriculum adaptive --adaptive_safety --out runs/cbf_adaptive_pref
  # controls with the SAME category mix as a finished adaptive run (no feedback from the policy):
  python train.py --safety cbf  --curriculum static --mix_from runs/cbf_adaptive --out runs/cbf_mix_static
  python train.py --safety cbf  --curriculum replay --mix_from runs/cbf_adaptive --out runs/cbf_mix_replay
  python train.py --space_dim 3 ...                         # 3D spheres
  python train.py --train_categories sparse --curriculum uniform --out runs/sparse_only

Outputs in --out:
  model.pt          weights, observation statistics, PPO + env config, trained category names
  metrics.csv       every --eval_every updates: evaluation of the UNFILTERED policy on all
                    categories (seen = trained on, heldout = never trained on), curriculum state
  train_losses.csv  every PPO update: losses, KL, LR, rewards, filter/stall statistics, and per
                    category the sampling probability in effect and the number of episodes started
                    (read by --mix_from)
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
from src.curriculum import SCORE_MODES, Curriculum, load_mix_from_run
from src.env import CBFNavEnv

# Metrics averaged over seen / held-out category groups and written to metrics.csv.
LOGGED_METRICS = ("collision_rate", "timeout_rate", "safe_success", "goal_rate",
                  "violation_rate", "violation_magnitude", "path_efficiency", "spl",
                  "episode_return", "value_loss", "cbf_penalty")

# Fixed columns of train_losses.csv (one row per PPO update); per-category columns are appended.
LOSS_LOG_COLUMNS = ("update", "step", "policy_loss", "value_loss", "entropy", "approx_kl",
                    "clip_fraction", "policy_std", "learning_rate", "epochs_completed", "kl_early_stop",
                    "mean_step_reward", "mean_task_reward", "mean_cbf_reward",
                    "filter_active_fraction", "escape_fraction", "stall_fraction",
                    "episodes_finished", "timeout_fraction")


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
    parser.add_argument("--curriculum", default="adaptive",
                        choices=["uniform", "fixed", "adaptive", "static", "replay"])
    parser.add_argument("--train_categories", nargs="+", default=None,
                        help="restrict training to these categories (names from TRAIN_CATEGORIES), "
                             "e.g. '--train_categories sparse'. Default: all training categories. "
                             "The curriculum then samples only from this pool and every category "
                             "outside it counts as held-out in the logs.")
    parser.add_argument("--adaptive_safety", action="store_true",
                        help="policy also outputs a preferred safety margin (Eqs. 12-14)")
    parser.add_argument("--cbf_reward_weight", type=float, default=0.5)
    parser.add_argument("--total_steps", type=int, default=2_500_000)
    parser.add_argument("--rollout_steps", type=int, default=4096)
    parser.add_argument("--eval_every", type=int, default=10, help="log-evaluation every N PPO updates")
    parser.add_argument("--eval_episodes", type=int, default=10,
                        help="episodes per category per log-evaluation (metrics.csv)")

    # ---- adaptive curriculum
    curriculum_group = parser.add_argument_group("adaptive curriculum")
    curriculum_group.add_argument("--curriculum_score", default="progress_band", choices=SCORE_MODES,
                                  help="progress_band = success-band bonus + learning progress (default)")
    curriculum_group.add_argument("--curriculum_signal", default="train", choices=["train", "eval"],
                                  help="train = outcomes of the training episodes (free, the default); "
                                       "eval = dedicated UNFILTERED evaluation of the training pool")
    curriculum_group.add_argument("--curriculum_every", type=int, default=2,
                                  help="PPO updates between curriculum updates")
    curriculum_group.add_argument("--curriculum_eval_episodes", type=int, default=20,
                                  help="episodes per category for --curriculum_signal eval")
    curriculum_group.add_argument("--softmax_beta", type=float, default=1.0, help="curriculum softmax temperature")
    curriculum_group.add_argument("--category_floor", type=float, default=0.10,
                                  help="minimum sampling probability of every category")
    curriculum_group.add_argument("--probability_smoothing", type=float, default=0.3,
                                  help="EMA step of the sampling probabilities (1 = no smoothing)")
    curriculum_group.add_argument("--mix_from", default=None,
                                  help="finished (adaptive) run folder whose category mix the 'static' / "
                                       "'replay' curricula copy")

    # ---- PPO / CBF-RL training setup
    ppo_group = parser.add_argument_group("PPO and CBF-RL training")
    ppo_group.add_argument("--update_action", default="executed", choices=["executed", "raw"],
                           help="executed = train on the action that was actually executed (CBF-filtered); "
                                "raw = old behaviour (log-prob of the raw action, filtered one executed)")
    ppo_group.add_argument("--learning_rate", type=float, default=3e-4)
    ppo_group.add_argument("--no_lr_anneal", action="store_true", help="keep the learning rate constant")
    ppo_group.add_argument("--entropy_coef", type=float, default=0.005)
    ppo_group.add_argument("--target_kl", type=float, default=0.02, help="<= 0 disables the KL early stop")
    ppo_group.add_argument("--std_floor", type=float, default=0.1, help="observation-normalizer std floor")
    ppo_group.add_argument("--stall_penalty", type=float, default=0.05, help="reward per stalled step")
    ppo_group.add_argument("--timeout_penalty", type=float, default=0.0,
                           help="reward subtracted at the time limit (CBF-RL paper uses 10)")
    ppo_group.add_argument("--no_nominal_escape", action="store_true",
                           help="disable the tangential escape when the filter freezes the robot")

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


class CategoryWindow:
    """Per-category outcomes of TRAINING episodes since the last curriculum update."""

    def __init__(self, num_categories):
        """Args:
            num_categories: int. Size of the training pool.
        """
        self.num_categories = num_categories
        self.reset()

    def reset(self):
        """Clear all counters.

        Returns:
            None.
        """
        size = self.num_categories
        self.episodes = np.zeros(size)
        self.successes = np.zeros(size)
        self.steps = np.zeros(size)
        self.violating_steps = np.zeros(size)
        self.violation_magnitude = np.zeros(size)
        self.intervention_magnitude = np.zeros(size)

    def add_step(self, pool_position, info):
        """Args:
            pool_position: int. Category position in the pool.
            info: dict returned by env.step.

        Returns:
            None.
        """
        self.steps[pool_position] += 1
        self.violating_steps[pool_position] += info["cbf_margin"] < 0
        self.violation_magnitude[pool_position] += info["violation_magnitude"]
        self.intervention_magnitude[pool_position] += info["intervention_magnitude"]

    def add_episode(self, pool_position, info):
        """Args:
            pool_position: int. Category position in the pool.
            info: dict returned by the episode's last env.step.

        Returns:
            None.
        """
        self.episodes[pool_position] += 1
        self.successes[pool_position] += info["safe_success"]

    def stats(self):
        """Returns:
            list of dicts in the format Curriculum.update expects.
        """
        result = []
        for position in range(self.num_categories):
            steps = max(self.steps[position], 1.0)
            episodes = self.episodes[position]
            result.append({
                "num_episodes": int(episodes),
                "success": self.successes[position] / episodes if episodes else float("nan"),
                "violation_rate": self.violating_steps[position] / steps,
                "violation_magnitude": self.violation_magnitude[position] / steps,
                "intervention_magnitude": self.intervention_magnitude[position] / steps,
            })
        return result


def evaluation_curriculum_stats(agent, eval_env, pool_indices, num_episodes, base_seed):
    """Curriculum signal from a dedicated UNFILTERED evaluation of the training pool.

    Args:
        agent: PPOAgent.
        eval_env: CBFNavEnv used only for evaluation.
        pool_indices: list[int]. Indices into ALL_CATEGORIES of the training pool.
        num_episodes: int. Episodes per category.
        base_seed: int. Layout seed offset (changed every call so the curriculum does not fit a
            fixed set of layouts).

    Returns:
        list of dicts in the format Curriculum.update expects.
    """
    stats = []
    for category_index in pool_indices:
        result = run_episodes(agent, eval_env, category_index, num_episodes, apply_filter=False,
                              base_seed=base_seed)
        stats.append({"num_episodes": num_episodes, "success": result["safe_success"],
                      "violation_rate": result["violation_rate"],
                      "violation_magnitude": result["violation_magnitude"],
                      "intervention_magnitude": result["intervention_magnitude"]})
    return stats


def build_curriculum(arguments, pool_names):
    """Create the Curriculum for the chosen mode (loading the mix of --mix_from if needed).

    Args:
        arguments: parsed training options.
        pool_names: list[str]. Training-pool category names.

    Returns:
        Curriculum.
    """
    static_probabilities = replay_schedule = None
    if arguments.curriculum in ("static", "replay"):
        if not arguments.mix_from:
            raise SystemExit(f"--curriculum {arguments.curriculum} needs --mix_from <finished adaptive run>")
        static_probabilities, replay_schedule = load_mix_from_run(arguments.mix_from, pool_names)
        print(f"mix from {arguments.mix_from}: overall episode mix "
              f"{dict(zip(pool_names, np.round(static_probabilities, 3)))}")
    floor = min(arguments.category_floor, 1.0 / len(pool_names))
    return Curriculum(len(pool_names), mode=arguments.curriculum,
                      score_mode=arguments.curriculum_score,
                      softmax_beta=arguments.softmax_beta,
                      category_floor=floor,
                      probability_smoothing=arguments.probability_smoothing,
                      static_probabilities=static_probabilities,
                      replay_schedule=replay_schedule,
                      seed=arguments.seed)


def train(arguments):
    """Run training: collect rollouts, update PPO, log losses, adapt the curriculum, evaluate.

    Every PPO update appends one row to <out>/train_losses.csv. Every `curriculum_every` updates
    the adaptive curriculum is updated from the training episodes (or a dedicated unfiltered
    evaluation, --curriculum_signal eval). Every `eval_every` updates the unfiltered policy is
    evaluated on all categories and logged to <out>/metrics.csv. The final model is saved to
    <out>/model.pt.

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
                           stall_penalty=arguments.stall_penalty,
                           timeout_penalty=arguments.timeout_penalty,
                           nominal_escape=not arguments.no_nominal_escape)
    train_env = CBFNavEnv(env_config)
    eval_env = CBFNavEnv(env_config)  # separate instance so evaluation never interrupts training

    pool_indices = resolve_training_pool(arguments.train_categories)
    pool_names = [ALL_CATEGORIES[index].name for index in pool_indices]
    heldout_indices = [index for index in range(len(ALL_CATEGORIES)) if index not in pool_indices]
    print(f"training categories: {pool_names} | curriculum: {arguments.curriculum} | "
          f"safety: {arguments.safety} | update action: {arguments.update_action}")

    curriculum = build_curriculum(arguments, pool_names)
    ppo_config = PPOConfig(learning_rate=arguments.learning_rate,
                           anneal_lr=not arguments.no_lr_anneal,
                           entropy_coef=arguments.entropy_coef,
                           target_kl=arguments.target_kl if arguments.target_kl > 0 else None,
                           std_floor=arguments.std_floor)
    agent = PPOAgent(train_env.observation_space.shape[0], train_env.action_space.shape[0],
                     ppo_config, observation_layout=train_env.observation_layout)
    discount_gamma = agent.config.discount_gamma
    space_dim, max_speed = env_config.space_dim, env_config.max_speed

    num_updates = arguments.total_steps // arguments.rollout_steps
    pool_position = curriculum.sample(0.0)
    observation, _reset_info = train_env.reset(seed=arguments.seed,
                                               options={"category": pool_indices[pool_position]})
    metrics_file = open(os.path.join(arguments.out, "metrics.csv"), "w", newline="")
    metrics_writer = None
    loss_columns = (list(LOSS_LOG_COLUMNS)
                    + [f"sampling_prob_{name}" for name in pool_names]
                    + [f"episodes_{name}" for name in pool_names])
    loss_file = open(os.path.join(arguments.out, "train_losses.csv"), "w", newline="")
    loss_writer = csv.DictWriter(loss_file, fieldnames=loss_columns)
    loss_writer.writeheader()
    total_env_steps = 0
    recent_episode_outcomes = []  # (safe_success, collided, timed_out) of training episodes since last log
    category_window = CategoryWindow(len(pool_names))

    for update_index in range(num_updates):
        progress = update_index / num_updates
        probabilities_in_effect = np.array(curriculum.current_probabilities(progress), dtype=float)
        buffer = RolloutBuffer()
        reward_sum = task_reward_sum = cbf_reward_sum = 0.0
        filter_active_steps = escape_steps = stalled_steps = 0
        episodes_started = np.zeros(len(pool_names))
        episodes_finished = timeouts = 0
        if update_index == 0:
            episodes_started[pool_position] += 1   # the very first episode
        for _rollout_step in range(arguments.rollout_steps):
            action, log_prob, value_estimate = agent.select_action(observation)
            next_observation, reward, terminated, truncated, info = train_env.step(action)
            reward_sum += reward
            task_reward_sum += info["task_reward"]
            cbf_reward_sum += info["cbf_reward"]
            filter_active_steps += info["filter_active"]
            escape_steps += info["escape_used"]
            stalled_steps += info["stalled"]
            category_window.add_step(pool_position, info)

            # Train on the action that was actually executed. If the filter (or the escape) changed
            # it, store the executed control in the policy's action space and its log-probability
            # under the behaviour policy; otherwise keep the sampled action unchanged.
            stored_action, stored_log_prob = action, log_prob
            if arguments.update_action == "executed" and info["filter_modified"]:
                stored_action = np.array(action, dtype=np.float32)
                stored_action[:space_dim] = info["executed_control"] / max_speed
                stored_log_prob = agent.log_prob_of(observation, stored_action)

            if truncated and not terminated:
                # Time-limit truncation is not a real terminal state: bootstrap from the critic.
                reward += discount_gamma * agent.estimate_value(next_observation)
            buffer.add(observation, stored_action, stored_log_prob, reward, terminated or truncated,
                       value_estimate)
            observation = next_observation
            if terminated or truncated:
                recent_episode_outcomes.append((info["safe_success"], info["collided"], info["timed_out"]))
                category_window.add_episode(pool_position, info)
                episodes_finished += 1
                timeouts += info["timed_out"]
                pool_position = curriculum.sample(progress)
                episodes_started[pool_position] += 1
                observation, _reset_info = train_env.reset(options={"category": pool_indices[pool_position]})
        total_env_steps += arguments.rollout_steps

        learning_rate = (arguments.learning_rate * (1.0 - progress) if ppo_config.anneal_lr
                         else arguments.learning_rate)
        update_stats = agent.update(buffer, agent.estimate_value(observation), learning_rate=learning_rate)

        loss_row = {"update": update_index + 1, "step": total_env_steps, **update_stats,
                    "mean_step_reward": reward_sum / arguments.rollout_steps,
                    "mean_task_reward": task_reward_sum / arguments.rollout_steps,
                    "mean_cbf_reward": cbf_reward_sum / arguments.rollout_steps,
                    "filter_active_fraction": filter_active_steps / arguments.rollout_steps,
                    "escape_fraction": escape_steps / arguments.rollout_steps,
                    "stall_fraction": stalled_steps / arguments.rollout_steps,
                    "episodes_finished": episodes_finished,
                    "timeout_fraction": timeouts / episodes_finished if episodes_finished else float("nan")}
        for position, name in enumerate(pool_names):
            loss_row[f"sampling_prob_{name}"] = float(probabilities_in_effect[position])
            loss_row[f"episodes_{name}"] = int(episodes_started[position])
        loss_writer.writerow({column: loss_row.get(column, float("nan")) for column in loss_columns})
        loss_file.flush()

        # ---- curriculum update (adaptive mode only; the other modes ignore it)
        if curriculum.mode == "adaptive" and (update_index + 1) % arguments.curriculum_every == 0:
            if arguments.curriculum_signal == "eval":
                curriculum_stats = evaluation_curriculum_stats(
                    agent, eval_env, pool_indices, arguments.curriculum_eval_episodes,
                    base_seed=50_000 + 1_000 * update_index)
            else:
                curriculum_stats = category_window.stats()
            curriculum.update(curriculum_stats)
            category_window.reset()

        # ---- periodic log-evaluation of the unfiltered policy on every category
        if (update_index + 1) % arguments.eval_every == 0:
            category_results = evaluate_unfiltered_policy(agent, eval_env, arguments.eval_episodes)
            seen_results = [category_results[index] for index in pool_indices]
            heldout_results = [category_results[index] for index in heldout_indices]

            log_row = {"step": total_env_steps}
            if recent_episode_outcomes:
                outcomes = np.array(recent_episode_outcomes, dtype=float)
                log_row["train_episode_safe_success"] = float(outcomes[:, 0].mean())
                log_row["train_episode_collision"] = float(outcomes[:, 1].mean())
                log_row["train_episode_timeout"] = float(outcomes[:, 2].mean())
            else:
                log_row["train_episode_safe_success"] = log_row["train_episode_collision"] = float("nan")
                log_row["train_episode_timeout"] = float("nan")
            for group_name, group_results in (("seen", seen_results), ("heldout", heldout_results)):
                for metric_name in LOGGED_METRICS:
                    log_row[f"{group_name}_{metric_name}"] = mean_metric(group_results, metric_name)
            for category_index, category in enumerate(ALL_CATEGORIES):
                log_row[f"violation_rate_{category.name}"] = category_results[category_index]["violation_rate"]
                log_row[f"safe_success_{category.name}"] = category_results[category_index]["safe_success"]
                log_row[f"timeout_rate_{category.name}"] = category_results[category_index]["timeout_rate"]
            current_probabilities = curriculum.current_probabilities(progress)
            for pool_position_index, category_name in enumerate(pool_names):
                log_row[f"sampling_prob_{category_name}"] = float(current_probabilities[pool_position_index])
                log_row[f"curriculum_score_{category_name}"] = float(curriculum.scores[pool_position_index])
                log_row[f"learning_progress_{category_name}"] = float(
                    curriculum.learning_progress[pool_position_index])
            recent_episode_outcomes = []

            if metrics_writer is None:
                metrics_writer = csv.DictWriter(metrics_file, fieldnames=list(log_row))
                metrics_writer.writeheader()
            metrics_writer.writerow(log_row)
            metrics_file.flush()
            print(f"[{total_env_steps:>9d}] seen: safe={log_row['seen_safe_success']:.2f} "
                  f"coll={log_row['seen_collision_rate']:.2f} tout={log_row['seen_timeout_rate']:.2f} "
                  f"viol={log_row['seen_violation_rate']:.3f} | "
                  f"not-trained-on: safe={log_row['heldout_safe_success']:.2f} | "
                  f"kl={update_stats['approx_kl']:.3f} lr={update_stats['learning_rate']:.1e} | "
                  f"probs={np.round(current_probabilities, 2)}")

    agent.save(os.path.join(arguments.out, "model.pt"), env_config=asdict(env_config),
               metadata={"train_categories": pool_names, "curriculum": arguments.curriculum,
                         "safety": arguments.safety, "seed": arguments.seed,
                         "total_steps": arguments.total_steps,
                         "update_action": arguments.update_action,
                         "curriculum_score": arguments.curriculum_score,
                         "curriculum_signal": arguments.curriculum_signal,
                         "mix_from": arguments.mix_from})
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
