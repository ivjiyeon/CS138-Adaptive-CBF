"""Visualize the navigation environment (no trained policy needed).

    python -m src.visualization.visualize_env --space_dim 2 --category dense --seed 0   # raw vs. CBF-filtered go-to-goal robot
    python -m src.visualization.visualize_env --space_dim 3 --category medium --seed 1  # same in 3D
    python -m src.visualization.visualize_env --all_categories --seed 0                 # layout of every category
    python -m src.visualization.visualize_env --show                                    # also open an interactive window

Figures are saved in results/environment/ by default. The drawing helpers (draw_environment, ...)
are also used by src/visualization/visualize_policy.py for trained policies. matplotlib is imported lazily so
that training does not need a display.
"""
import argparse
import os

import numpy as np

from src.config import EnvConfig
from src.env import CBFNavEnv


# ====================================================================== drawing helpers
def greedy_goal_policy(env):
    """Simple hand-written policy used only for visualization: head straight to the goal.

    Args:
        env: CBFNavEnv. Its current robot and goal positions are used.

    Returns:
        np.ndarray, shape (action_dim,). Unit vector pointing from the robot to the goal in
        the first space_dim entries; the optional preferred-margin entry (if the env has
        adaptive_safety) is 0, i.e. the middle of its range.
    """
    direction_to_goal = env.goal_position - env.position
    direction_to_goal = direction_to_goal / (np.linalg.norm(direction_to_goal) + 1e-8)
    action = np.zeros(env.action_space.shape[0])
    action[:env.space_dim] = direction_to_goal
    return action


def rollout_with_trajectory(env, category_index, seed, apply_filter):
    """Run one full episode with the greedy go-to-goal policy and record the path.

    The layout is determined by (category_index, seed), so calling this twice with
    apply_filter False/True gives two runs on the identical layout. After the call the env
    still holds that episode's obstacles, so draw_environment can be called right away.

    Args:
        env: CBFNavEnv to run in.
        category_index: int. Index into env.categories.
        seed: int. Seed of the layout (and disturbance noise).
        apply_filter: bool. True -> execute CBF-filtered actions; False -> raw actions.

    Returns:
        positions: np.ndarray, shape (num_steps + 1, space_dim). Robot positions incl. start.
        final_info: dict. The info dict of the last step (collided, reached_goal,
            ever_violated, safe_success, path_efficiency, ...).
    """
    env.apply_filter = apply_filter
    env.reset(seed=seed, options={"category": category_index})
    positions = [env.position.copy()]
    episode_over = False
    while not episode_over:
        _observation, _reward, terminated, truncated, final_info = env.step(greedy_goal_policy(env))
        positions.append(env.position.copy())
        episode_over = terminated or truncated
    return np.array(positions), final_info


def describe_outcome(final_info):
    """Args:
        final_info: dict. Info dict returned by the last env.step of an episode.

    Returns:
        str. Short human-readable outcome used in plot titles.
    """
    if final_info["collided"]:
        return "COLLISION"
    if final_info["reached_goal"] and final_info["ever_violated"]:
        return "reached goal, but entered the unsafe set (h < 0)"
    if final_info["reached_goal"]:
        return "reached goal safely"
    return "time limit reached"


def draw_sphere(axis, center, radius, color, alpha, wireframe):
    """Draw a sphere on a 3D matplotlib axis.

    Args:
        axis: matplotlib Axes3D.
        center: np.ndarray, shape (3,). Sphere center.
        radius: float. Sphere radius.
        color: matplotlib color.
        alpha: float. Opacity.
        wireframe: bool. True -> wireframe (used for the safety margin), False -> solid surface.

    Returns:
        None. Draws on the axis.
    """
    azimuth_angles = np.linspace(0, 2 * np.pi, 24)
    polar_angles = np.linspace(0, np.pi, 12)
    sphere_x_coordinates = center[0] + radius * np.outer(np.cos(azimuth_angles), np.sin(polar_angles))
    sphere_y_coordinates = center[1] + radius * np.outer(np.sin(azimuth_angles), np.sin(polar_angles))
    sphere_z_coordinates = center[2] + radius * np.outer(np.ones_like(azimuth_angles), np.cos(polar_angles))
    if wireframe:
        axis.plot_wireframe(sphere_x_coordinates, sphere_y_coordinates, sphere_z_coordinates,
                            color=color, alpha=alpha, linewidth=0.4)
    else:
        axis.plot_surface(sphere_x_coordinates, sphere_y_coordinates, sphere_z_coordinates,
                          color=color, alpha=alpha, linewidth=0)


def draw_environment(env, axis, positions=None, final_info=None, title=None):
    """Draw the env's current layout (and optionally a trajectory) on a matplotlib axis.

    Shows obstacles (solid), the CBF safety boundary at distance min_safety_distance from each
    obstacle (dashed in 2D, wireframe in 3D), the start (green dot), the goal and its radius
    (star), and the trajectory. A collision is marked with a red X.

    Args:
        env: CBFNavEnv holding the layout to draw (call reset or rollout_with_trajectory first).
        axis: matplotlib Axes (2D axes for space_dim=2, Axes3D for space_dim=3).
        positions: np.ndarray, shape (num_points, space_dim) or None. Trajectory to overlay.
        final_info: dict or None. Last-step info; only used to mark a collision point.
        title: str or None. Axis title.

    Returns:
        None. Draws on the axis.
    """
    config = env.config
    half_world = config.world_size / 2
    safety_radii = env.obstacle_radii + config.min_safety_distance

    if env.space_dim == 2:
        from matplotlib.patches import Circle
        for obstacle_index, (center, radius) in enumerate(zip(env.obstacle_centers, env.obstacle_radii)):
            axis.add_patch(Circle(center, radius, color="tab:red", alpha=0.6,
                                  label="obstacle" if obstacle_index == 0 else None))
            axis.add_patch(Circle(center, safety_radii[obstacle_index], fill=False, linestyle="--",
                                  edgecolor="tab:red", label="safety boundary (h = 0)" if obstacle_index == 0 else None))
        axis.add_patch(Circle(env.goal_position, config.goal_radius, color="tab:green", alpha=0.25))
        axis.set_xlim(-half_world, half_world)
        axis.set_ylim(-half_world, half_world)
        axis.set_aspect("equal")
        if positions is not None:
            axis.plot(positions[:, 0], positions[:, 1], color="tab:blue", linewidth=2, label="trajectory")
        axis.scatter(*env.start_position, color="green", s=60, zorder=5, label="start")
        axis.scatter(*env.goal_position, color="gold", marker="*", s=220, edgecolor="black", zorder=5, label="goal")
        if final_info is not None and final_info["collided"]:
            axis.scatter(*positions[-1], color="black", marker="x", s=120, zorder=6, label="collision")
    else:
        for center, radius, safety_radius in zip(env.obstacle_centers, env.obstacle_radii, safety_radii):
            draw_sphere(axis, center, radius, color="tab:red", alpha=0.45, wireframe=False)
            draw_sphere(axis, center, safety_radius, color="tab:red", alpha=0.15, wireframe=True)
        axis.set_xlim(-half_world, half_world)
        axis.set_ylim(-half_world, half_world)
        axis.set_zlim(-half_world, half_world)
        axis.set_box_aspect((1, 1, 1))
        if positions is not None:
            axis.plot(positions[:, 0], positions[:, 1], positions[:, 2], color="tab:blue",
                      linewidth=2, label="trajectory")
        axis.scatter(*env.start_position, color="green", s=60, label="start")
        axis.scatter(*env.goal_position, color="gold", marker="*", s=220, edgecolor="black", label="goal")
        if final_info is not None and final_info["collided"]:
            axis.scatter(*positions[-1], color="black", marker="x", s=120, label="collision")

    if title:
        axis.set_title(title, fontsize=10)


def plot_filter_comparison(env, category_index, seed, output_path, show):
    """Figure with two panels on the same layout: raw policy actions vs. CBF-filtered actions.

    The same go-to-goal policy is used in both panels, so differences come only from the
    safety filter.

    Args:
        env: CBFNavEnv to use.
        category_index: int. Category whose layout is drawn.
        seed: int. Layout seed.
        output_path: str. Where the PNG is saved (folders are created).
        show: bool. True -> also open an interactive window.

    Returns:
        str. The path of the saved figure.
    """
    import matplotlib.pyplot as plt
    projection = "3d" if env.space_dim == 3 else None
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.5), subplot_kw={"projection": projection})
    category_name = env.categories[category_index].name

    for axis, apply_filter, label in zip(axes, (False, True), ("CBF filter OFF (raw policy)", "CBF filter ON")):
        positions, final_info = rollout_with_trajectory(env, category_index, seed, apply_filter)
        title = (f"{label}\n{describe_outcome(final_info)} | steps={len(positions) - 1}, "
                 f"path efficiency={final_info['path_efficiency']:.2f}")
        draw_environment(env, axis, positions, final_info, title)
    axes[0].legend(fontsize=8, loc="upper left")
    figure.suptitle(f"{env.space_dim}D navigation, category '{category_name}', seed {seed} "
                    f"(greedy go-to-goal policy)", y=1.02)
    figure.tight_layout()
    return save_and_show(figure, output_path, show)


def plot_category_gallery(env, seed, output_path, show):
    """Figure with the layout of every category (training and held-out) for one seed.

    Args:
        env: CBFNavEnv to use (its categories list defines the panels).
        seed: int. Layout seed shared by all panels.
        output_path: str. Where the PNG is saved (folders are created).
        show: bool. True -> also open an interactive window.

    Returns:
        str. The path of the saved figure.
    """
    import matplotlib.pyplot as plt
    num_categories = len(env.categories)
    num_columns = 4
    num_rows = int(np.ceil(num_categories / num_columns))
    projection = "3d" if env.space_dim == 3 else None
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(4.2 * num_columns, 4.2 * num_rows),
                                subplot_kw={"projection": projection}, squeeze=False)
    for panel_index, axis in enumerate(axes.ravel()):
        if panel_index >= num_categories:
            axis.axis("off")
            continue
        category = env.categories[panel_index]
        env.reset(seed=seed, options={"category": panel_index})
        title = (f"{category.name}\n{category.num_obstacles} obstacles, radius {category.radius_range}, "
                 f"noise {category.noise_std}")
        draw_environment(env, axis, title=title)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    figure.suptitle(f"Environment categories ({env.space_dim}D, seed {seed})", y=1.02)
    figure.tight_layout()
    return save_and_show(figure, output_path, show)


def save_and_show(figure, output_path, show):
    """Save a figure (creating the folder) and optionally display it.

    Args:
        figure: matplotlib Figure.
        output_path: str. PNG path.
        show: bool. True -> call plt.show() (needs an interactive backend).

    Returns:
        str. The output path.
    """
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)
    return output_path


def resolve_category_index(category_argument, categories):
    """Convert a --category command-line value (name or index) to an index.

    Args:
        category_argument: str. A category name such as "dense" or an integer string such as "2".
        categories: list[Category]. Categories to search.

    Returns:
        int. Index into categories. Raises SystemExit with the valid names if not found.
    """
    names = [category.name for category in categories]
    if category_argument in names:
        return names.index(category_argument)
    if category_argument.isdigit() and int(category_argument) < len(categories):
        return int(category_argument)
    raise SystemExit(f"Unknown category '{category_argument}'. Valid: {names} or an index 0..{len(names) - 1}")


def main():
    """Command-line entry point for visualizing the environment (see the module docstring).

    Without flags: draws the 'dense' category (2D, seed 0) twice on the same layout, with the
    CBF filter off and on, using a simple go-to-goal policy, and saves it to results/.
    With --all_categories: draws one panel per category instead.

    Args:
        None (reads --space_dim, --category, --seed, --all_categories, --output, --show
        from the command line).

    Returns:
        None. Prints the path of the saved figure.
    """
    parser = argparse.ArgumentParser(description="Visualize the CBF navigation environment")
    parser.add_argument("--space_dim", type=int, default=2, choices=[2, 3])
    parser.add_argument("--category", default="dense", help="category name or index")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all_categories", action="store_true",
                        help="draw the layout of every category instead of a rollout")
    parser.add_argument("--output", default=None, help="PNG path (default: results/environment/env_*.png)")
    parser.add_argument("--show", action="store_true", help="also open an interactive window")
    arguments = parser.parse_args()

    if not arguments.show:
        import matplotlib
        matplotlib.use("Agg")  # no display needed (e.g. on a cluster)

    env = CBFNavEnv(EnvConfig(space_dim=arguments.space_dim))
    if arguments.all_categories:
        output_path = arguments.output or os.path.join(
            "results", "environment", f"env_dim{arguments.space_dim}_all_categories_seed{arguments.seed}.png")
        saved_path = plot_category_gallery(env, arguments.seed, output_path, arguments.show)
    else:
        category_index = resolve_category_index(arguments.category, env.categories)
        category_name = env.categories[category_index].name
        output_path = arguments.output or os.path.join(
            "results", "environment", f"env_dim{arguments.space_dim}_{category_name}_seed{arguments.seed}.png")
        saved_path = plot_filter_comparison(env, category_index, arguments.seed, output_path, arguments.show)
    print("saved", saved_path)


if __name__ == "__main__":
    main()
