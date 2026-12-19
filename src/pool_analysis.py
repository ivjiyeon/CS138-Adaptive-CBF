"""Task-pool diagnostics: is the set of source tasks diverse and relevant enough for a curriculum?

A curriculum can only help if the pool of training tasks contains tasks that
  (1) are solvable (feasibility ceiling > current performance),
  (2) cannot already be solved by a trivial controller (headroom for learning), and
  (3) differ from each other in what the policy has to learn (diversity).
This module measures those three properties for every Category of src/config.py using only NumPy and SciPy
(no PyTorch), so it runs in a few minutes on one CPU.

Main entry points:
    measure_layout_geometry   -> occupied area, start-goal connectivity (feasibility) and path tortuosity
    run_reactive_controller   -> success of "drive straight to the goal + CBF filter" (no learning at all)
    summarize_category        -> both of the above aggregated over many random layouts of one category
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from src.env import CBFNavEnv


def build_world_grid(world_size, grid_resolution):
    """Create the 2D grid of points used to rasterize obstacles.

    Args:
        world_size: float. Side length of the square world (world is [-world_size/2, world_size/2]^2).
        grid_resolution: float. Distance between neighbouring grid points.

    Returns:
        grid_points: np.ndarray, shape (grid_size * grid_size, 2). Coordinates of every grid point.
        cell_index_matrix: np.ndarray, shape (grid_size, grid_size). Flat index of every grid cell.
        grid_size: int. Number of grid points along one axis.
    """
    half_world = world_size / 2
    axis_coordinates = np.arange(-half_world, half_world + 1e-9, grid_resolution)
    grid_size = len(axis_coordinates)
    grid_x, grid_y = np.meshgrid(axis_coordinates, axis_coordinates, indexing="ij")
    grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    cell_index_matrix = np.arange(grid_size * grid_size).reshape(grid_size, grid_size)
    return grid_points, cell_index_matrix, grid_size


def build_free_space_graph(free_space_mask, cell_index_matrix, grid_resolution):
    """Build an 8-connected weighted graph over the free (safe) grid cells.

    Args:
        free_space_mask: np.ndarray of bool, shape (grid_size, grid_size). True where h(x) >= 0.
        cell_index_matrix: np.ndarray, shape (grid_size, grid_size). Flat index of every cell.
        grid_resolution: float. Distance between neighbouring grid points (edge length of straight moves).

    Returns:
        scipy.sparse.csr_matrix of shape (grid_size**2, grid_size**2). Entry (a, b) is the Euclidean
        distance between cells a and b if both are free and neighbours, otherwise 0 (no edge).
    """
    grid_size = free_space_mask.shape[0]
    edge_sources, edge_targets, edge_lengths = [], [], []
    for shift_along_x, shift_along_y in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        if shift_along_y >= 0:
            source_slice = (slice(0, grid_size - shift_along_x), slice(0, grid_size - shift_along_y))
            target_slice = (slice(shift_along_x, grid_size), slice(shift_along_y, grid_size))
        else:
            source_slice = (slice(0, grid_size - shift_along_x), slice(-shift_along_y, grid_size))
            target_slice = (slice(shift_along_x, grid_size), slice(0, grid_size + shift_along_y))
        both_cells_free = free_space_mask[source_slice] & free_space_mask[target_slice]
        edge_sources.append(cell_index_matrix[source_slice][both_cells_free])
        edge_targets.append(cell_index_matrix[target_slice][both_cells_free])
        edge_lengths.append(np.full(both_cells_free.sum(),
                                    grid_resolution * np.hypot(shift_along_x, shift_along_y)))
    return coo_matrix((np.concatenate(edge_lengths),
                       (np.concatenate(edge_sources), np.concatenate(edge_targets))),
                      shape=(grid_size ** 2, grid_size ** 2)).tocsr()


def measure_layout_geometry(environment, grid_resolution=0.1):
    """Measure how hard the CURRENT layout of the environment is, independent of any policy.

    The safe set is rasterized as {x : h(x) >= 0} with the environment's own barrier definition
    h(x) = min_i ||x - center_i|| - radius_i - min_safety_distance. A layout is feasible when the
    start cell and at least one cell within goal_radius of the goal lie in the same connected
    component of the safe set.

    Args:
        environment: CBFNavEnv, 2D, already reset (uses its start, goal and obstacles).
        grid_resolution: float. Rasterization step; smaller is more exact but slower.

    Returns:
        occupied_fraction: float. Fraction of the world that is unsafe (h < 0).
        is_feasible: bool. True if a safe path from start to goal region exists.
        tortuosity: float. Shortest safe path length divided by the straight start-goal distance
            (1.0 = straight line is almost free; NaN if the layout is infeasible).
    """
    config = environment.config
    half_world = config.world_size / 2
    grid_points, cell_index_matrix, grid_size = build_world_grid(config.world_size, grid_resolution)

    center_to_grid_distances = np.linalg.norm(
        grid_points[:, None, :] - environment.obstacle_centers[None, :, :], axis=2)
    barrier_values = (center_to_grid_distances - environment.obstacle_radii[None, :]
                      - config.min_safety_distance).min(axis=1)
    free_space_mask = (barrier_values >= 0).reshape(grid_size, grid_size)
    occupied_fraction = float(1.0 - free_space_mask.mean())

    start_cell = tuple(np.clip(np.round((environment.start_position + half_world) / grid_resolution)
                               .astype(int), 0, grid_size - 1))
    goal_region_mask = (np.linalg.norm(grid_points - environment.goal_position, axis=1)
                        .reshape(grid_size, grid_size) < config.goal_radius) & free_space_mask
    component_labels, _num_components = ndimage.label(free_space_mask, structure=np.ones((3, 3)))
    start_label = component_labels[start_cell]
    if start_label == 0 or not np.any(goal_region_mask & (component_labels == start_label)):
        return occupied_fraction, False, float("nan")

    free_space_graph = build_free_space_graph(free_space_mask, cell_index_matrix, grid_resolution)
    distances_from_start = dijkstra(free_space_graph, directed=False, indices=cell_index_matrix[start_cell])
    shortest_path_length = distances_from_start[cell_index_matrix[goal_region_mask]].min()
    return occupied_fraction, True, float(shortest_path_length / environment.start_goal_distance)


def run_reactive_controller(environment, max_steps=1000):
    """Run one episode of the learning-free baseline 'drive straight at the goal, let the CBF filter fix it'.

    The action is the unit vector toward the goal; the environment must have apply_filter=True so the
    CBF safety filter modifies it. This controller has no memory and no map, exactly the information
    a feed-forward policy with the 5 nearest obstacles has. If a learned policy does not beat it, the
    task pool offers little to learn.

    Args:
        environment: CBFNavEnv, already reset, with apply_filter=True.
        max_steps: int. Time limit of the episode.

    Returns:
        outcome: str. "goal" (reached), "collision" or "timeout".
        was_safe_success: bool. True if the goal was reached without ever entering the unsafe set h < 0.
    """
    for _step in range(max_steps):
        direction_to_goal = environment.goal_position - environment.position
        action = direction_to_goal / max(np.linalg.norm(direction_to_goal), 1e-8)
        _observation, _reward, _terminated, _truncated, info = environment.step(action)
        if info["reached_goal"]:
            return "goal", bool(info["safe_success"])
        if info["collided"]:
            return "collision", False
    return "timeout", False


def summarize_category(environment, category_index, num_layouts, base_seed=1000, grid_resolution=0.1,
                       run_reactive=True):
    """Aggregate geometry and reactive-controller statistics over random layouts of one category.

    Args:
        environment: CBFNavEnv with apply_filter=True (the same instance may be reused for all categories).
        category_index: int. Index into environment.categories.
        num_layouts: int. Number of random layouts (seeds base_seed ... base_seed + num_layouts - 1).
        base_seed: int. First layout seed; use the same value for every category and method.
        grid_resolution: float. Rasterization step for measure_layout_geometry.
        run_reactive: bool. If False only the geometry is measured (about 20x faster).

    Returns:
        dict with
            category: str. Category name.
            nominal_cover: float. Expected disc area fraction N * pi * r_mean^2 / world_area (ignores overlap).
            occupied_fraction: float. Mean unsafe fraction of the world (includes the d_min margin).
            feasible_rate: float. Fraction of layouts with a safe path = ceiling for ANY policy's success.
            mean_tortuosity / p90_tortuosity: float. Path-length ratio over feasible layouts
                (close to 1.0 means no detours are needed, i.e. little to learn beyond local avoidance).
            reactive_goal_rate / reactive_safe_success / reactive_timeout_rate / reactive_collision_rate:
                float. Outcomes of run_reactive_controller (only if run_reactive).
    """
    category = environment.categories[category_index]
    config = environment.config
    occupied_fractions, feasibility_flags, tortuosities = [], [], []
    outcomes, safe_flags = [], []
    for layout_index in range(num_layouts):
        environment.reset(seed=base_seed + layout_index, options={"category": category_index})
        occupied_fraction, is_feasible, tortuosity = measure_layout_geometry(environment, grid_resolution)
        occupied_fractions.append(occupied_fraction)
        feasibility_flags.append(is_feasible)
        tortuosities.append(tortuosity)
        if run_reactive:
            outcome, was_safe_success = run_reactive_controller(environment)
            outcomes.append(outcome)
            safe_flags.append(was_safe_success)
    tortuosities = np.array(tortuosities)
    summary = {
        "category": category.name,
        "nominal_cover": config.obstacle_count(category) * np.pi * np.mean(category.radius_range) ** 2
                         / config.world_size ** 2,
        "occupied_fraction": float(np.mean(occupied_fractions)),
        "feasible_rate": float(np.mean(feasibility_flags)),
        "mean_tortuosity": float(np.nanmean(tortuosities)),
        "p90_tortuosity": float(np.nanpercentile(tortuosities, 90)),
    }
    if run_reactive:
        summary.update({
            "reactive_goal_rate": float(np.mean([outcome == "goal" for outcome in outcomes])),
            "reactive_safe_success": float(np.mean(safe_flags)),
            "reactive_timeout_rate": float(np.mean([outcome == "timeout" for outcome in outcomes])),
            "reactive_collision_rate": float(np.mean([outcome == "collision" for outcome in outcomes])),
        })
    return summary
