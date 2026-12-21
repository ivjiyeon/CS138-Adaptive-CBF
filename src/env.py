"""Gymnasium navigation environment with CBF safety filtering and CBF reward shaping.

space_dim=2 -> discs, space_dim=3 -> spheres. The same code path handles both.

Action:  [control_1 .. control_dim] in [-1, 1] (scaled by max_speed). If adaptive_safety is
         on, one extra entry is mapped to the preferred extra clearance in [0, max_preferred_margin].
Reset:   options={"category": int} selects the environment category (curriculum hook).
Toggle:  env.apply_filter = True/False decides whether the filtered or the raw action is
         executed. CBF quantities are computed either way, so the unfiltered policy can be
         evaluated (violation rate, intervention magnitude) without executing the filter.

Visualization of the environment lives in src/visualization/visualize_env.py
(python -m src.visualization.visualize_env --help).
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
        observation_dim = self.space_dim + self.config.num_observed_obstacles * (self.space_dim + 2)
        self.action_space = spaces.Box(-1.0, 1.0, (action_dim,), np.float32)
        observation_dim += self.space_dim * self.config.policy_memory
        self.observation_space = spaces.Box(-np.inf, np.inf, (observation_dim,), np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        """Start a new episode with a freshly sampled obstacle layout.

        Args:
            seed: int or None. Seeds the environment's random generator (layout + noise).
            options: dict or None. {"category": int} index into self.categories (default 0), or
                {"category_spec": Category} to run a category that is not in self.categories
                (used by the continuous curriculum; takes precedence over "category").

        Returns:
            observation: np.ndarray, shape (observation_dim,). First observation.
            info: dict with the key "category" (name of the sampled category).
        """
        super().reset(seed=seed)
        options = options or {}
        category_specification = options.get("category_spec")
        if category_specification is not None:
            # Continuous-curriculum hook: a freshly built Category (see src/curricula/continuous_curriculum.py).
            self.category_index = -1
            self.category = category_specification
        else:
            self.category_index = options.get("category", 0)
            self.category = self.categories[self.category_index]
        if self.config.certify_eval_routes:
            from src.layouts import feasible_route
            for _ in range(500):
                self._sample_layout()
                if (len(self.obstacle_radii) == self.config.obstacle_count(self.category)
                        and feasible_route(self.start_position, self.goal_position,
                                           self.obstacle_centers, self.obstacle_radii, self.config)):
                    break
            else:
                raise RuntimeError("No certified evaluation layout after 500 draws")
        else:
            self._sample_layout()
        self.previous_control = np.zeros(self.space_dim)
        self.step_count = 0
        self.ever_violated = False   # becomes True once the robot enters the unsafe set {h < 0}
        self.path_length = 0.0
        return self._build_observation(), {"category": self.category.name}

    def _sample_layout(self):
        """Randomly place start, goal and obstacles for the current category.

        Default: start on the left face of the world (first coordinate fixed), goal on the right
        face; with config.randomize_start_goal both are uniform in the world. Obstacle centers are rejection-sampled so they do not cover the start or goal.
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

        if config.randomize_start_goal:
            # Paper setting: start and goal anywhere (kept at least min_start_goal_distance apart).
            self.start_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
            for _attempt in range(100):
                self.goal_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
                if np.linalg.norm(self.goal_position - self.start_position) >= config.min_start_goal_distance:
                    break
        else:
            self.start_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
            self.start_position[0] = -sampling_limit
            self.goal_position = random_generator.uniform(-sampling_limit, sampling_limit, self.space_dim)
            self.goal_position[0] = sampling_limit

        centers, radii = [], []
        for _obstacle in range(config.obstacle_count(self.category)):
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
        surface distance): [center offset (space_dim), radius, surface distance]. Missing
        obstacles are padded with zeros and surface distance 1.0 ("far away").

        Args:
            None (uses current robot and obstacle state).

        Returns:
            np.ndarray, shape (observation_dim,), dtype float32.
        """
        config = self.config
        world_size = config.world_size
        obstacle_features = np.zeros((config.num_observed_obstacles, self.space_dim + 2),
                                     dtype=np.float32)
        obstacle_features[:, -1] = 1.0

        if len(self.obstacle_radii):
            relative_centers = self.obstacle_centers - self.position
            surface_distances = np.linalg.norm(relative_centers, axis=1) - self.obstacle_radii
            nearest_indices = np.argsort(surface_distances)[:config.num_observed_obstacles]
            for slot_index, obstacle_index in enumerate(nearest_indices):
                obstacle_features[slot_index, :self.space_dim] = relative_centers[obstacle_index] / world_size
                obstacle_features[slot_index, self.space_dim] = self.obstacle_radii[obstacle_index] / world_size
                obstacle_features[slot_index, self.space_dim + 1] = surface_distances[obstacle_index] / world_size

        goal_offset = (self.goal_position - self.position) / world_size
        return np.concatenate([goal_offset, obstacle_features.ravel(), self.previous_control if config.policy_memory else []]).astype(np.float32)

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
                path_efficiency: (start-goal distance - goal_radius) / travelled distance, capped at 1.
                    The episode ends once the robot is within goal_radius of the goal, so the
                    straight-line reference must stop goal_radius short of the goal; otherwise
                    the ratio can exceed 1,
                executed_action: np.ndarray, shape (action_dim,). The action that was actually
                    executed in policy units ([-1, 1]); equals the raw action when the filter is
                    off. Used by the optional filter-imitation loss of the agent,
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
        half_world_for_walls = config.world_size / 2 if config.wall_barriers else None
        obstacle_margins = cbf.compute_cbf_margins(
            self.position, raw_control, self.obstacle_centers, self.obstacle_radii,
            config.min_safety_distance, config.cbf_alpha, half_world=half_world_for_walls)
        min_cbf_margin = float(min(obstacle_margins.min(initial=np.inf), 10.0))
        safe_control = cbf.filter_action_with_cbf(
            self.position, raw_control, self.obstacle_centers, self.obstacle_radii,
            config.min_safety_distance, config.cbf_alpha, config.max_speed, half_world=half_world_for_walls)
        executed_control = safe_control if self.apply_filter else raw_control
        intervention_magnitude = float(np.sum((raw_control - safe_control) ** 2))

        self.previous_control = executed_control / config.max_speed
        # Dynamics: x_dot = u + disturbance
        previous_goal_distance = np.linalg.norm(self.goal_position - self.position)
        if self.category.noise_std > 0:
            disturbance = random_generator.normal(0.0, self.category.noise_std, self.space_dim)
        else:
            disturbance = 0.0
        new_position = self.position + (executed_control + disturbance) * config.time_step
        left_the_world = bool(np.any(np.abs(new_position) >= config.world_size / 2))
        new_position = np.clip(new_position, -config.world_size / 2, config.world_size / 2)
        self.path_length += float(np.linalg.norm(new_position - self.position))
        self.position = new_position
        self.step_count += 1

        goal_distance = float(np.linalg.norm(self.goal_position - self.position))
        clearance = self._min_clearance()
        hit_wall = config.wall_barriers and left_the_world
        collided = bool(clearance < 0.0 or hit_wall)
        reached_goal = goal_distance < config.goal_radius
        wall_clearance = float((config.world_size / 2 - np.abs(self.position)).min())
        if clearance < config.min_safety_distance or (config.wall_barriers
                                                      and wall_clearance < config.min_safety_distance):
            self.ever_violated = True  # entered the unsafe set {h < 0}
        timed_out = bool(self.step_count >= config.max_episode_steps and not (collided or reached_goal))

        # Rewards
        # Anti-stall term: the CBF filter can freeze the robot in front of an obstacle (timeouts).
        executed_speed = float(np.linalg.norm(executed_control))
        stall_speed = config.stall_speed_fraction * config.max_speed
        stall_penalty = (config.stall_penalty_weight * max(0.0, 1.0 - executed_speed / stall_speed)
                         if not reached_goal else 0.0)
        task_reward = (config.progress_reward_weight * (previous_goal_distance - goal_distance)
                       + config.goal_bonus * reached_goal
                       - config.collision_penalty * collided
                       + config.step_reward
                       - config.timeout_penalty * timed_out
                       - stall_penalty)
        cbf_reward = (min(min_cbf_margin, 0.0)
                      + np.exp(-intervention_magnitude / config.intervention_sigma ** 2) - 1.0)  # Eq. 4
        reward = task_reward + config.cbf_reward_weight * cbf_reward                            # Eq. 5
        if config.adaptive_safety:                                                              # Eqs. 13-14
            preference_slack = clearance - config.min_safety_distance - preferred_margin
            reward += (config.preference_reward_weight * preferred_margin
                       - config.preference_penalty_weight * max(0.0, -preference_slack) ** 2)

        reward = reward * config.reward_scale
        terminated = bool(collided or reached_goal)
        truncated = timed_out
        executed_action = np.empty_like(clipped_action)
        executed_action[:self.space_dim] = executed_control / config.max_speed
        if config.adaptive_safety:
            executed_action[self.space_dim] = clipped_action[self.space_dim]
        ideal_path_length = max(self.start_goal_distance - config.goal_radius, 1e-8)
        info = {
            "cbf_margin": min_cbf_margin,
            "violation_magnitude": max(0.0, -min_cbf_margin),
            "intervention_magnitude": intervention_magnitude,
            "clearance": clearance,
            "wall_clearance": wall_clearance,
            "preferred_margin": preferred_margin,
            "collided": bool(collided),
            "reached_goal": bool(reached_goal),
            "ever_violated": self.ever_violated,
            "safe_success": bool(reached_goal and not collided and not self.ever_violated),
            "path_efficiency": min(1.0, ideal_path_length / max(self.path_length, 1e-8)),
            "executed_action": executed_action,
            "task_reward": float(task_reward),
            "cbf_reward": float(cbf_reward),
        }
        return self._build_observation(), float(reward), terminated, truncated, info
