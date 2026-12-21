"""Visualize a TRAINED policy: trajectories and safety time series (CBF filter off vs. on).

    python -m src.visualization.visualize_policy --checkpoint runs/experiments/dim2/cbf_adaptive/seed0/model.pt \\
        --categories dense dense_noisy heldout_dense --seed 0
    python -m src.visualization.visualize_policy --checkpoint ... --show        # also open interactive windows

Saved in --results_dir, which by default MIRRORS the run folder (see src/paths.py), e.g.
results/experiments/dim2/cbf_adaptive/seed0/ (run_name is derived from the checkpoint path):
    policy_<run_name>_trajectories.png     one row per category: raw policy (filter OFF) vs.
                                           filtered (filter ON) on the identical layout
    policy_<run_name>_safety_timeseries.png  clearance beyond the safety margin, CBF margin,
                                           filter intervention and goal distance / preferred margin

The policy is run deterministically (mean action). "Filter OFF" executes the raw policy action,
so it shows what the policy itself has learned; "filter ON" shows the CBF-filtered behavior.
The drawing code is shared with env.py (3D layouts are drawn as spheres).
"""
import argparse
import os

import numpy as np

from src.agent import PPOAgent
from src.config import EnvConfig
from src.env import CBFNavEnv
from src.paths import derive_run_name, results_directory_for
from src.visualization.visualize_env import (describe_outcome, draw_environment, resolve_category_index,
                               save_and_show)


def load_trained_policy(checkpoint_path):
    """Rebuild the environment and agent that were saved by train_parallel.py.

    Args:
        checkpoint_path: str. Path to model.pt (it stores the EnvConfig used for training).

    Returns:
        agent: PPOAgent with restored weights and observation statistics.
        env: CBFNavEnv built from the stored EnvConfig (all categories, incl. held-out).
    """
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    env = CBFNavEnv(EnvConfig(**checkpoint["env_config"]))
    agent, _env_config = PPOAgent.load(checkpoint_path, env.observation_space.shape[0],
                                       env.action_space.shape[0])
    return agent, env


def rollout_policy(agent, env, category_index, seed, apply_filter):
    """Run one episode with the trained policy and record the path and per-step safety signals.

    The layout is fixed by (category_index, seed), so calling this twice with apply_filter
    False/True gives two runs on the identical layout. Afterwards the env still holds that
    episode's obstacles, so draw_environment can be called right away.

    Args:
        agent: Policy exposing select_action(observation, deterministic) -> (action, log_prob, value).
        env: CBFNavEnv to run in.
        category_index: int. Index into env.categories.
        seed: int. Seed of the layout (and disturbance noise).
        apply_filter: bool. True -> execute CBF-filtered actions; False -> raw policy actions.

    Returns:
        positions: np.ndarray, shape (num_steps + 1, space_dim). Robot positions incl. start.
        step_infos: list[dict]. The env info dict of every step (clearance, cbf_margin,
            intervention_magnitude, preferred_margin, ...).
    """
    env.apply_filter = apply_filter
    observation, _reset_info = env.reset(seed=seed, options={"category": category_index})
    positions = [env.position.copy()]
    step_infos = []
    episode_over = False
    while not episode_over:
        action, _log_prob, _value = agent.select_action(observation, deterministic=True)
        observation, _reward, terminated, truncated, info = env.step(action)
        positions.append(env.position.copy())
        step_infos.append(info)
        episode_over = terminated or truncated
    return np.array(positions), step_infos


def plot_trajectory_grid(agent, env, category_indices, seed, run_name, output_path, show):
    """Grid of trajectories: one row per category, columns = filter OFF (raw) and filter ON.

    Each panel title states the outcome (collision / safe goal / unsafe goal / time limit),
    the number of steps and the path efficiency.

    Args:
        agent: Trained policy (see rollout_policy).
        env: CBFNavEnv.
        category_indices: list[int]. Categories to draw, one row each.
        seed: int. Layout seed shared by all panels of a row.
        run_name: str. Used in the figure title.
        output_path: str. PNG path.
        show: bool. Whether to open an interactive window.

    Returns:
        str. Path of the saved figure.
    """
    import matplotlib.pyplot as plt
    projection = "3d" if env.space_dim == 3 else None
    num_rows = len(category_indices)
    figure, axes = plt.subplots(num_rows, 2, figsize=(12, 5.8 * num_rows), squeeze=False,
                                subplot_kw={"projection": projection})
    column_labels = (("CBF filter OFF (raw policy)", False), ("CBF filter ON", True))

    for row_index, category_index in enumerate(category_indices):
        category_name = env.categories[category_index].name
        for column_index, (label, apply_filter) in enumerate(column_labels):
            positions, step_infos = rollout_policy(agent, env, category_index, seed, apply_filter)
            final_info = step_infos[-1]
            title = (f"{category_name} - {label}\n{describe_outcome(final_info)} | "
                     f"steps={len(step_infos)}, path efficiency={final_info['path_efficiency']:.2f}")
            draw_environment(env, axes[row_index, column_index], positions, final_info, title)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    figure.suptitle(f"Trained policy {run_name} ({env.space_dim}D, seed {seed}, deterministic)", y=1.0)
    figure.tight_layout()
    return save_and_show(figure, output_path, show)


def plot_safety_time_series(agent, env, category_index, seed, run_name, output_path, show):
    """Time series of the safety signals for one episode, filter OFF vs. ON.

    Panels:
      1. clearance minus min_safety_distance (>= 0 is inside the safe set; < 0 is unsafe),
      2. raw-action CBF margin m_t (< 0 means the raw action violates the CBF condition),
      3. filter intervention ||u_raw - u_safe||^2 (how much the filter had to change the action),
      4. adaptive-safety envs: preferred margin vs. actual clearance beyond d_min;
         otherwise: distance to the goal.

    Args:
        agent: Trained policy (see rollout_policy).
        env: CBFNavEnv.
        category_index: int. Category of the episode.
        seed: int. Layout seed.
        run_name: str. Used in the figure title.
        output_path: str. PNG path.
        show: bool. Whether to open an interactive window.

    Returns:
        str. Path of the saved figure.
    """
    import matplotlib.pyplot as plt
    category_name = env.categories[category_index].name
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    time_step = env.config.time_step
    min_safety_distance = env.config.min_safety_distance

    for apply_filter, label, color in ((False, "CBF filter OFF (raw policy)", "tab:orange"),
                                       (True, "CBF filter ON", "tab:blue")):
        positions, step_infos = rollout_policy(agent, env, category_index, seed, apply_filter)
        times = np.arange(1, len(step_infos) + 1) * time_step
        clearance_beyond_margin = np.array([info["clearance"] for info in step_infos]) - min_safety_distance
        cbf_margins = np.array([info["cbf_margin"] for info in step_infos])
        interventions = np.array([info["intervention_magnitude"] for info in step_infos])

        axes[0, 0].plot(times, clearance_beyond_margin, color=color, label=label)
        axes[0, 1].plot(times, cbf_margins, color=color, label=label)
        axes[1, 0].plot(times, interventions, color=color, label=label)
        if env.config.adaptive_safety:
            preferred_margins = np.array([info["preferred_margin"] for info in step_infos])
            axes[1, 1].plot(times, preferred_margins, color=color, linestyle="--",
                            label=f"preferred margin ({label})")
            axes[1, 1].plot(times, clearance_beyond_margin, color=color, alpha=0.5,
                            label=f"actual clearance beyond d_min ({label})")
        else:
            goal_distances = np.linalg.norm(positions[1:] - env.goal_position, axis=1)
            axes[1, 1].plot(times, goal_distances, color=color, label=label)

    axes[0, 0].axhline(0.0, color="red", linestyle=":")
    axes[0, 0].set_title("Clearance beyond safety margin (below 0 = unsafe set)")
    axes[0, 0].set_ylabel("clearance - d_min")
    axes[0, 1].axhline(0.0, color="red", linestyle=":")
    axes[0, 1].set_title("Raw-action CBF margin m_t (below 0 = CBF violated)")
    axes[0, 1].set_ylabel("margin")
    axes[1, 0].set_title("Filter intervention ||u_raw - u_safe||^2")
    axes[1, 0].set_ylabel("squared deviation")
    if env.config.adaptive_safety:
        axes[1, 1].set_title("Preferred margin vs. actual clearance")
        axes[1, 1].set_ylabel("distance")
    else:
        axes[1, 1].set_title("Distance to goal")
        axes[1, 1].set_ylabel("distance")
    for axis in axes.ravel():
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=8)
    if env.config.adaptive_safety:
        axes[1, 1].legend(fontsize=6)
    figure.suptitle(f"Safety signals of {run_name} ({env.space_dim}D, category '{category_name}', seed {seed})")
    figure.tight_layout()
    return save_and_show(figure, output_path, show)


def main():
    """Command-line entry point: visualize a trained checkpoint (see the module docstring).

    Args:
        None (reads --checkpoint, --categories, --seed, --results_dir, --show from the command line).

    Returns:
        None. Prints the path of every saved figure.
    """
    parser = argparse.ArgumentParser(description="Visualize a trained CBF-RL policy")
    parser.add_argument("--checkpoint", required=True, help="path to model.pt saved by train_parallel.py")
    parser.add_argument("--categories", nargs="+", default=["dense", "dense_noisy", "heldout_dense"],
                        help="category names or indices (one trajectory row each)")
    parser.add_argument("--seed", type=int, default=0, help="layout seed")
    parser.add_argument("--results_dir", default=None,
                        help="output folder (default: mirror of the checkpoint folder under results/)")
    parser.add_argument("--show", action="store_true", help="also open interactive windows")
    arguments = parser.parse_args()

    if not arguments.show:
        import matplotlib
        matplotlib.use("Agg")  # no display needed (e.g. on a cluster)

    agent, env = load_trained_policy(arguments.checkpoint)
    run_name = derive_run_name(arguments.checkpoint)
    results_dir = arguments.results_dir or results_directory_for(os.path.dirname(arguments.checkpoint))
    category_indices = [resolve_category_index(argument, env.categories) for argument in arguments.categories]

    trajectory_path = plot_trajectory_grid(
        agent, env, category_indices, arguments.seed, run_name,
        os.path.join(results_dir, f"policy_{run_name}_trajectories.png"), arguments.show)
    time_series_path = plot_safety_time_series(
        agent, env, category_indices[0], arguments.seed, run_name,
        os.path.join(results_dir, f"policy_{run_name}_safety_timeseries.png"), arguments.show)
    print("saved", trajectory_path)
    print("saved", time_series_path)


if __name__ == "__main__":
    main()
