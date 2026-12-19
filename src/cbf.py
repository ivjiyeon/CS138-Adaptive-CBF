"""Control barrier function (CBF) utilities for a single-integrator robot (x_dot = u).

Here f(x) = 0 and g(x) = identity. For every spherical obstacle i:
    h_i(x)    = ||x - center_i|| - radius_i - min_safety_distance
    Lgh_i(x)  = (x - center_i) / ||x - center_i||            (gradient of h_i)
so the CBF condition is   Lgh_i . u + alpha * h_i >= 0.

This module is pure numpy and independent of the environment, so it can be reused when
porting to MuJoCo / Isaac Lab (replace compute_barrier with your own h and gradients).
"""
import numpy as np


def compute_wall_barrier(position, half_world, min_safety_distance):
    """Barrier values and gradients of the world walls, h = distance_to_wall - min_safety_distance.

    Args:
        position: np.ndarray, shape (space_dim,). Robot position.
        half_world: float. The world is the cube [-half_world, half_world]^space_dim.
        min_safety_distance: float. Margin kept to every wall (same d_min as for obstacles).

    Returns:
        barrier_values: np.ndarray, shape (2 * space_dim,). Order: lower walls of every axis, then upper walls.
        barrier_gradients: np.ndarray, shape (2 * space_dim, space_dim). +e_axis for a lower wall (moving up is
            safer), -e_axis for an upper wall.
    """
    space_dim = len(position)
    barrier_values = np.concatenate([position + half_world, half_world - position]) - min_safety_distance
    identity = np.eye(space_dim)
    barrier_gradients = np.concatenate([identity, -identity], axis=0)
    return barrier_values, barrier_gradients


def compute_barrier(position, obstacle_centers, obstacle_radii, min_safety_distance):
    """Compute barrier values h_i(x) and their gradients Lgh_i(x) for all obstacles.

    Args:
        position: np.ndarray, shape (space_dim,). Robot position x.
        obstacle_centers: np.ndarray, shape (num_obstacles, space_dim). Obstacle centers.
        obstacle_radii: np.ndarray, shape (num_obstacles,). Obstacle radii.
        min_safety_distance: float. Extra physical margin d_min around each obstacle.

    Returns:
        barrier_values: np.ndarray, shape (num_obstacles,). h_i(x) >= 0 means safe.
        barrier_gradients: np.ndarray, shape (num_obstacles, space_dim). Unit vectors
            pointing from each obstacle center to the robot.
    """
    offsets = position[None, :] - obstacle_centers
    distances = np.linalg.norm(offsets, axis=1)
    barrier_values = distances - obstacle_radii - min_safety_distance
    barrier_gradients = offsets / np.maximum(distances, 1e-8)[:, None]
    return barrier_values, barrier_gradients


def compute_cbf_margins(position, control, obstacle_centers, obstacle_radii,
                        min_safety_distance, cbf_alpha, half_world=None):
    """Per-obstacle CBF margin  m_i = Lfh + Lgh * u + alpha * h  (Eq. 2).

    A negative margin means the given control violates the CBF condition for that obstacle.

    Args:
        position: np.ndarray, shape (space_dim,). Robot position.
        control: np.ndarray, shape (space_dim,). Control (velocity) to be checked.
        obstacle_centers: np.ndarray, shape (num_obstacles, space_dim).
        obstacle_radii: np.ndarray, shape (num_obstacles,).
        min_safety_distance: float. Minimum physical safety margin d_min.
        cbf_alpha: float. Class-K gain alpha.
        half_world: float or None. If given, the four world walls are added as extra constraints.

    Returns:
        np.ndarray, shape (num_obstacles [+ 2 * space_dim walls],). CBF margin of the control for each
        constraint (empty array if there are none).
    """
    barrier_values, barrier_gradients = compute_barrier(
        position, obstacle_centers, obstacle_radii, min_safety_distance)
    if half_world is not None:
        wall_values, wall_gradients = compute_wall_barrier(position, half_world, min_safety_distance)
        barrier_values = np.concatenate([barrier_values, wall_values])
        barrier_gradients = np.concatenate([barrier_gradients, wall_gradients], axis=0)
    return barrier_gradients @ control + cbf_alpha * barrier_values


def filter_action_with_cbf(position, raw_control, obstacle_centers, obstacle_radii,
                           min_safety_distance, cbf_alpha, max_speed, max_iterations=20, half_world=None):
    """Minimal-deviation safe control (the CBF safety filter, Eq. 1).

    Solves  min ||u - raw_control||^2  subject to all CBF half-space constraints using
    cyclic projection (exact for one active constraint, converges for several), then clips
    the result to the speed limit. Clipping can in rare cases re-violate a constraint; for
    a strict QP with input bounds replace this with cvxpy / qpsolvers.

    Args:
        position: np.ndarray, shape (space_dim,). Robot position.
        raw_control: np.ndarray, shape (space_dim,). Control proposed by the policy.
        obstacle_centers: np.ndarray, shape (num_obstacles, space_dim).
        obstacle_radii: np.ndarray, shape (num_obstacles,).
        min_safety_distance: float. Minimum physical safety margin d_min.
        cbf_alpha: float. Class-K gain alpha.
        max_speed: float. Maximum allowed control norm.
        max_iterations: int. Maximum number of projection sweeps over the obstacles.
        half_world: float or None. If given, the four world walls are projected onto after the obstacles.

    Returns:
        np.ndarray, shape (space_dim,). The safe control u_safe closest to raw_control.
    """
    safe_control = np.array(raw_control, dtype=np.float64)
    if len(obstacle_radii) == 0 and half_world is None:
        return safe_control

    barrier_values, barrier_gradients = compute_barrier(
        position, obstacle_centers, obstacle_radii, min_safety_distance)
    if half_world is not None:
        wall_values, wall_gradients = compute_wall_barrier(position, half_world, min_safety_distance)
        barrier_values = np.concatenate([barrier_values, wall_values])
        barrier_gradients = np.concatenate([barrier_gradients, wall_gradients], axis=0)

    for _sweep in range(max_iterations):
        any_constraint_active = False
        for obstacle_index in range(len(barrier_values)):
            slack = (barrier_gradients[obstacle_index] @ safe_control
                     + cbf_alpha * barrier_values[obstacle_index])
            if slack < 0.0:
                # Gradient has unit norm, so this is the exact projection onto the half-space.
                safe_control = safe_control - slack * barrier_gradients[obstacle_index]
                any_constraint_active = True
        if not any_constraint_active:
            break

    control_norm = np.linalg.norm(safe_control)
    if control_norm > max_speed:
        safe_control *= max_speed / control_norm
    return safe_control
