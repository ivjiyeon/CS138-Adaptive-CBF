"""Gymnasium navigation environment with CBF safety filtering and CBF reward shaping.

space_dim=2 -> discs, space_dim=3 -> spheres. The same code path handles both.

Action:  [control_1 .. control_dim] in [-1, 1] (scaled by max_speed). If adaptive_safety is
         on, one extra entry is mapped to the preferred extra clearance in [0, max_preferred_margin].
Reset:   options={"category": int} selects the environment category (curriculum hook).
Toggle:  env.apply_filter = True/False decides whether the filtered or the raw action is
         executed. CBF quantities are computed either way, so the unfiltered policy can be
         evaluated (violation rate, intervention magnitude) without executing the filter.

Visualization of the environment lives in src/visualize_env.py
(python -m src.visualize_env --help).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import src.cbf as cbf
from src.config import EnvConfig, ALL_CATEGORIES


class CBFNavEnv(gym.Env):
    """Point-robot navigation to a goal among spherical obstacles with a CBF safety filter."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig = None, categories=None):
        """Build the environment.

        Args:
            config: EnvConfig with all environment hyper-parameters (defaults if None).
            categories: list[Category] selectable through reset(options={"category": index}).
                Defaults to ALL_CATEGORIES (training + held-out).

        Returns:
            None. Sets self.action_space and self.observation_space.
        """
        super().__init__()
        self.config = config or EnvConfig()
        self.categories = categories or ALL_CATEGORIES
        self.space_dim = self.config.space_dim
        self.apply_filter = self.config.apply_filter

        action_dim = self.space_dim + int(self.config.adaptive_safety)
        # Per obstacle slot: center offset (space_dim), radius, surface distance [, present flag]
        self.slot_size = self.space_dim + 2 + int(self.config.observe_slot_mask)
        observation_dim = self.space_dim + self.config.num_observed_obstacles * self.slot_size
        # Read by the agent's masked normalizer (src/normalization.py).
        self.observation_layout = {
            "goal_dims": self.space_dim,
            "num_slots": self.config.num_observed_obstacles,
            "slot_size": self.slot_size,
            "has_mask": bool(self.config.observe_slot_mask),
        }
        self.action_space = spaces.Box(-1.0, 1.0, (action_dim,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (observation_dim,), np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        """Start a new episode with a freshly sampled obstacle layout.

        Args:
            seed: int or None. Seeds the environment's random generator (layout + noise).
            options: dict or None. {"category": int} index into self.categories (default 0).

        Returns:
            observation: np.ndarray, shape (observation_dim,). First observation.
            info: dict with the key "category" (name of the sampled category).
        """
        super().reset(seed=seed)
        category_index = (options or {}).get("category", 0)
        self.category_index = category_index
        self.category = self.categories[category_index]
        self._sample_layout()
        self.step_count = 0
        self.ever_violated = False   # becomes True once the robot enters the unsafe set {h < 0}
        self.path_length = 0.0
        self.stalled_steps = 0       # consecutive steps with executed speed below the stall threshold
        self.escape_sign = 0.0       # side chosen for the nominal escape (kept for the whole stall)
        self.escaping = False        # escape stays on until the filter stops acting
        return self._build_observation(), {"category": self.category.name}

    def _sample_layout(self):
        """Randomly place start, goal and obstacles for the current category.

        Start is on the left face of the world (first coordinate fixed), goal on the right
        face. Obstacle centers are rejection-sampled so they do not cover the start or goal.
        Obstacles may overlap each other, which naturally creates narrow passages.

        Args:
            None (uses self.category, self.config and self.np_random).

        Returns:
            None. Sets start_position, goal_position, position, obstacle_centers,
            obstacle_radii and start_goal_distance.
        """
        config, random_generator = self.config, self.np_random
        half_world = config.world_size / 2
        sampling_limit = half_world - 1.0

        self.start_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
        self.start_position[0] = -sampling_limit
        self.goal_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
        self.goal_position[0] = sampling_limit

        centers, radii = [], []
        for _obstacle in range(self.category.num_obstacles):
            for _attempt in range(50):
                radius = random_generator.uniform(*self.category.radius_range)
                center = random_generator.uniform(-half_world, half_world, self.space_dim)
                clear_of_start = (np.linalg.norm(center - self.start_position)
                                  > radius + config.min_safety_distance + 1.0)
                clear_of_goal = (np.linalg.norm(center - self.goal_position)
                                 > radius + config.goal_radius + 1.0)
                if clear_of_start and clear_of_goal:
                    centers.append(center)
                    radii.append(radius)
                    break

        self.obstacle_centers = np.array(centers).reshape(-1, self.space_dim)
        self.obstacle_radii = np.array(radii)
        self.position = self.start_position.copy()
        self.start_goal_distance = float(np.linalg.norm(self.goal_position - self.start_position))

    # -------------------------------------------------------------------- obs
    def _build_observation(self):
        """Build the observation: goal offset plus features of the nearest obstacles.

        Features are scaled by world_size. For each of the k nearest obstacles (sorted by
        surface distance): [center offset (space_dim), radius, surface distance, present].
        Missing obstacles are padded with zeros, surface distance 1.0 ("far away") and present=0.
        The present flag only exists if config.observe_slot_mask is True.

        Args:
            None (uses current robot and obstacle state).

        Returns:
            np.ndarray, shape (observation_dim,), dtype float32.
        """
        config = self.config
        world_size = config.world_size
        obstacle_features = np.zeros((config.num_observed_obstacles, self.slot_size), dtype=np.float32)
        obstacle_features[:, self.space_dim + 1] = 1.0

        if len(self.obstacle_radii):
            relative_centers = self.obstacle_centers - self.position
            surface_distances = np.linalg.norm(relative_centers, axis=1) - self.obstacle_radii
            nearest_indices = np.argsort(surface_distances)[:config.num_observed_obstacles]
            for slot_index, obstacle_index in enumerate(nearest_indices):
                obstacle_features[slot_index, :self.space_dim] = relative_centers[obstacle_index] / world_size
                obstacle_features[slot_index, self.space_dim] = self.obstacle_radii[obstacle_index] / world_size
                obstacle_features[slot_index, self.space_dim + 1] = surface_distances[obstacle_index] / world_size
                if config.observe_slot_mask:
                    obstacle_features[slot_index, self.space_dim + 2] = 1.0

        goal_offset = (self.goal_position - self.position) / world_size
        return np.concatenate([goal_offset, obstacle_features.ravel()]).astype(np.float32)

    def _min_clearance(self):
        """Distance from the robot to the nearest obstacle surface (negative = inside).

        Args:
            None (uses current robot and obstacle state).

        Returns:
            float. Minimum surface distance, or inf if there are no obstacles.
        """
        if len(self.obstacle_radii) == 0:
            return np.inf
        center_distances = np.linalg.norm(self.position - self.obstacle_centers, axis=1)
        return float((center_distances - self.obstacle_radii).min())

    def _escape_direction(self):
        """Unit vector tangent to the most constraining obstacle, pointing roughly toward the goal.

        Used by the nominal escape: when the filter has frozen the robot in front of an obstacle,
        sliding along the obstacle surface breaks the deadlock. The side is chosen once per stall
        (self.escape_sign) so the robot does not oscillate.

        Args:
            None (uses current robot and obstacle state).

        Returns:
            np.ndarray, shape (space_dim,). Unit tangent vector (zeros if there are no obstacles).
        """
        if len(self.obstacle_radii) == 0:
            return np.zeros(self.space_dim)
        barrier_values, barrier_gradients = cbf.compute_barrier(
            self.position, self.obstacle_centers, self.obstacle_radii, self.config.min_safety_distance)
        normal = barrier_gradients[int(np.argmin(barrier_values))]
        goal_direction = self.goal_position - self.position
        goal_direction = goal_direction / max(np.linalg.norm(goal_direction), 1e-8)
        tangent = goal_direction - (goal_direction @ normal) * normal
        if np.linalg.norm(tangent) < 1e-3:
            # Goal is exactly behind the obstacle: take any direction orthogonal to the normal.
            helper = np.zeros(self.space_dim)
            helper[int(np.argmin(np.abs(normal)))] = 1.0
            tangent = helper - (helper @ normal) * normal
        tangent = tangent / max(np.linalg.norm(tangent), 1e-8)
        if self.escape_sign == 0.0:
            self.escape_sign = 1.0
        return self.escape_sign * tangent

    # ------------------------------------------------------------------- step
    def step(self, action):
        """Advance the simulation by one time step.

        Pipeline: scale the action -> compute CBF margins and the safe (filtered) control for
        the RAW action -> execute raw or safe control (self.apply_filter) -> integrate the
        dynamics with disturbance -> compute task, CBF and (optionally) preference rewards.

        Args:
            action: array-like, shape (action_dim,). Policy output, clipped to [-1, 1].

        Returns:
            observation: np.ndarray, next observation.
            reward: float, task reward + cbf_reward_weight * CBF reward (+ preference reward).
            terminated: bool, True on collision or goal reached.
            truncated: bool, True when the time limit is hit.
            info: dict with
                cbf_margin: min over obstacles of the raw-action CBF margin (m_t, Eq. 3),
                violation_magnitude: max(0, -cbf_margin) (v_t, Eq. 6),
                intervention_magnitude: ||raw_control - safe_control||^2,
                clearance: distance to nearest obstacle surface after the step,
                preferred_margin: preferred extra clearance output by the policy (0 if disabled),
                collided / reached_goal / ever_violated / safe_success: bool episode flags,
                timed_out: bool, True if the time limit ended the episode,
                path_efficiency: min(1, (start-goal distance - goal_radius) / travelled distance).
                    The goal counts as reached goal_radius before its center, so the straight-line
                    length of a successful path is start_goal_distance - goal_radius; the old
                    formula used start_goal_distance and could exceed 1,
                executed_control: the control that was actually applied (before the disturbance),
                filter_modified: bool, True if the executed control differs from the raw control
                    (filter intervention or nominal escape); the trainer then stores the
                    executed action for the PPO update,
                filter_active: bool, True if the CBF filter changed the raw control,
                escape_used: bool, True if the nominal escape was added on this step,
                stalled: bool, True if the executed speed was below the stall threshold,
                task_reward / cbf_reward: the two reward components before weighting
                (reward = task_reward + cbf_reward_weight * cbf_reward [+ preference reward]).
        """
        config, random_generator = self.config, self.np_random
        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        raw_control = clipped_action[:self.space_dim] * config.max_speed
        if config.adaptive_safety:
            preferred_margin = 0.5 * (clipped_action[self.space_dim] + 1.0) * config.max_preferred_margin
        else:
            preferred_margin = 0.0

        # CBF quantities for the RAW policy action (Eqs. 1-3, 6, 9)
        obstacle_margins = cbf.compute_cbf_margins(
            self.position, raw_control, self.obstacle_centers, self.obstacle_radii,
            config.min_safety_distance, config.cbf_alpha)
        min_cbf_margin = float(min(obstacle_margins.min(initial=np.inf), 10.0))
        safe_control = cbf.filter_action_with_cbf(
            self.position, raw_control, self.obstacle_centers, self.obstacle_radii,
            config.min_safety_distance, config.cbf_alpha, config.max_speed)
        intervention_magnitude = float(np.sum((raw_control - safe_control) ** 2))
        filter_active = intervention_magnitude > 1e-12
        executed_control = safe_control if self.apply_filter else raw_control

        # Nominal escape: the filter only removes the unsafe velocity component, so a policy that
        # pushes straight into an obstacle is frozen at the boundary until the time limit. After
        # stall_patience frozen steps, add a tangential velocity and filter again.
        escape_used = False
        if not filter_active:
            self.escaping = False
            self.escape_sign = 0.0
        elif self.stalled_steps >= config.stall_patience:
            self.escaping = True
        if self.apply_filter and config.nominal_escape and filter_active and self.escaping:
            escape_control = raw_control + config.escape_speed_fraction * config.max_speed * self._escape_direction()
            executed_control = cbf.filter_action_with_cbf(
                self.position, escape_control, self.obstacle_centers, self.obstacle_radii,
                config.min_safety_distance, config.cbf_alpha, config.max_speed)
            escape_used = True
        filter_modified = bool(np.sum((executed_control - raw_control) ** 2) > 1e-12)

        executed_speed = float(np.linalg.norm(executed_control))
        stalled = executed_speed < config.stall_speed_fraction * config.max_speed
        self.stalled_steps = self.stalled_steps + 1 if stalled else 0

        # Dynamics: x_dot = u + disturbance
        previous_goal_distance = np.linalg.norm(self.goal_position - self.position)
        if self.category.noise_std > 0:
            disturbance = random_generator.normal(0.0, self.category.noise_std, self.space_dim)
        else:
            disturbance = 0.0
        new_position = self.position + (executed_control + disturbance) * config.time_step
        new_position = np.clip(new_position, -config.world_size / 2, config.world_size / 2)
        self.path_length += float(np.linalg.norm(new_position - self.position))
        self.position = new_position
        self.step_count += 1

        goal_distance = float(np.linalg.norm(self.goal_position - self.position))
        clearance = self._min_clearance()
        collided = clearance < 0.0
        reached_goal = goal_distance < config.goal_radius
        if clearance < config.min_safety_distance:  # entered the unsafe set {h < 0}
            self.ever_violated = True

        # Rewards
        truncated = bool(self.step_count >= config.max_episode_steps and not (collided or reached_goal))
        task_reward = (config.progress_reward_weight * (previous_goal_distance - goal_distance)
                       + config.goal_bonus * reached_goal
                       - config.collision_penalty * collided
                       - config.stall_penalty * (stalled and not reached_goal)   # anti-stall term
                       - config.timeout_penalty * truncated
                       - 0.01)
        cbf_reward = (min(min_cbf_margin, 0.0)
                      + np.exp(-intervention_magnitude / config.intervention_sigma ** 2) - 1.0)  # Eq. 4
        reward = task_reward + config.cbf_reward_weight * cbf_reward                            # Eq. 5
        if config.adaptive_safety:                                                              # Eqs. 13-14
            preference_slack = clearance - config.min_safety_distance - preferred_margin
            reward += (config.preference_reward_weight * preferred_margin
                       - config.preference_penalty_weight * max(0.0, -preference_slack) ** 2)

        terminated = bool(collided or reached_goal)
        shortest_length = max(self.start_goal_distance - config.goal_radius, 1e-8)
        info = {
            "cbf_margin": min_cbf_margin,
            "violation_magnitude": max(0.0, -min_cbf_margin),
            "intervention_magnitude": intervention_magnitude,
            "clearance": clearance,
            "preferred_margin": preferred_margin,
            "collided": bool(collided),
            "reached_goal": bool(reached_goal),
            "ever_violated": self.ever_violated,
            "safe_success": bool(reached_goal and not collided and not self.ever_violated),
            "timed_out": truncated,
            "path_efficiency": float(min(1.0, shortest_length / max(self.path_length, 1e-8))),
            "executed_control": np.asarray(executed_control, dtype=np.float64),
            "filter_modified": filter_modified,
            "filter_active": bool(filter_active),
            "escape_used": escape_used,
            "stalled": bool(stalled),
            "task_reward": float(task_reward),
            "cbf_reward": float(cbf_reward),
        }
        return self._build_observation(), float(reward), terminated, truncated, info
