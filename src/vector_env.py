"""Batched (parallel) version of CBFNavEnv: N independent navigation environments advanced by one NumPy call.

The physics, CBF margins, safety filter, rewards and observations are the same as in src/env.py (the unit test
tests/test_vector_env.py replays identical layouts and actions through both and compares every output), but all
N environments are processed together as arrays, so one `step` costs about as much as stepping a few
environments one after another. This is the CPU analogue of the 4096 parallel IsaacLab environments of the
CBF-RL paper.

Differences to CBFNavEnv:
  * Environments auto-reset: when an episode ends, the row is immediately re-sampled (the observation returned
    by `step` is already the first observation of the NEW episode). The last observation of the finished
    episode is returned separately as `terminal_observations`.
  * Every environment can run a different Category. A `category_sampler` callable chooses the category of each
    new episode (this is where a curriculum plugs in), together with an opaque `label` that is handed back in
    the finished-episode summaries (for example the category position or the continuous difficulty).
  * Obstacle arrays are padded to `max_obstacles`; padded slots are ignored everywhere.
"""
import numpy as np

from src.config import ALL_CATEGORIES, EnvConfig

PADDING_BARRIER_VALUE = 1e9   # barrier value of padded (non-existent) obstacles: never active, never nearest


class VectorizedCBFNavEnv:
    """N independent CBFNavEnv instances stepped together with array operations."""

    def __init__(self, config=None, num_envs=64, categories=None, max_obstacles=None,
                 category_sampler=None, seed=0, family_sampler=None, structured_fraction=0.):
        """Build the parallel environment and reset every sub-environment.

        Args:
            config: EnvConfig. Environment hyper-parameters shared by all sub-environments (default EnvConfig()).
            num_envs: int. Number of parallel sub-environments N.
            categories: list[Category]. Categories the default sampler draws from uniformly
                (default ALL_CATEGORIES). Also used to size the padding.
            max_obstacles: int or None. Padding size M. None -> the largest obstacle_count of `categories`.
                A category with more obstacles than M raises ValueError.
            category_sampler: callable(env_index: int) -> (Category, label) or None. Called once per new episode
                of sub-environment `env_index`. None -> uniform over `categories`, label = index in `categories`.
            seed: int. Seed of the random generator (layouts and dynamics noise).

        Returns:
            None. Sets observation_dim, action_dim and the first observations (self.observations).
        """
        self.config = config or EnvConfig()
        self.num_envs = num_envs
        self.categories = categories or ALL_CATEGORIES
        self.space_dim = self.config.space_dim
        self.random_generator = np.random.default_rng(seed)
        self.max_obstacles = (max_obstacles if max_obstacles is not None
                              else max(self.config.obstacle_count(category) for category in self.categories))
        self.category_sampler = category_sampler or self._uniform_category_sampler
        self.apply_filter = self.config.apply_filter

        self.action_dim = self.space_dim + int(self.config.adaptive_safety)
        self.observation_dim = self.space_dim + self.config.num_observed_obstacles * (self.space_dim + 2)
        self.observation_dim += self.space_dim * self.config.policy_memory
        half_world = self.config.world_size / 2
        self.half_world = half_world

        num_envs, space_dim, max_obstacles = self.num_envs, self.space_dim, self.max_obstacles
        self.positions = np.zeros((num_envs, space_dim))
        self.start_positions = np.zeros((num_envs, space_dim))
        self.goal_positions = np.zeros((num_envs, space_dim))
        self.obstacle_centers = np.zeros((num_envs, max_obstacles, space_dim))
        self.obstacle_radii = np.zeros((num_envs, max_obstacles))
        self.obstacle_valid = np.zeros((num_envs, max_obstacles), dtype=bool)
        self.noise_stds = np.zeros(num_envs)
        self.start_goal_distances = np.ones(num_envs)
        self.step_counts = np.zeros(num_envs, dtype=int)
        self.path_lengths = np.zeros(num_envs)
        self.ever_violated = np.zeros(num_envs, dtype=bool)
        self.episode_labels = [None] * num_envs
        self.episode_category_names = [""] * num_envs
        self.episode_violating_steps = np.zeros(num_envs)
        self.episode_violation_sum = np.zeros(num_envs)
        self.episode_intervention_sum = np.zeros(num_envs)
        self.observations = np.zeros((num_envs, self.observation_dim), dtype=np.float32)
        self.previous_controls = np.zeros_like(self.positions)
        self.structured_fraction = structured_fraction
        self.family_sampler = family_sampler
        self.families = ["random"] * num_envs
        self.reset_all()

    # ------------------------------------------------------------------ reset
    def _uniform_category_sampler(self, env_index):
        """Default category sampler: uniform over self.categories.

        Args:
            env_index: int. Sub-environment that is about to start a new episode (unused).

        Returns:
            (Category, label) where label is the position of the category in self.categories.
        """
        category_position = int(self.random_generator.integers(len(self.categories)))
        return self.categories[category_position], category_position

    def reset_all(self):
        """Start a new episode in every sub-environment.

        Args:
            None.

        Returns:
            np.ndarray, shape (num_envs, observation_dim), float32. First observations.
        """
        self.reset_envs(np.arange(self.num_envs))
        return self.observations.copy()

    def reset_envs(self, env_indices):
        """Re-sample the layout of the given sub-environments and refresh their observations.

        Args:
            env_indices: array-like of int. Sub-environments that start a new episode.

        Returns:
            None. Updates positions, layouts, counters and self.observations for those rows.
        """
        for env_index in np.asarray(env_indices, dtype=int):
            category, label = self.category_sampler(int(env_index))
            requested = None
            skill = category.skill_tier >= 0
            if skill:
                from src.curricula.skills import RANDOM_SKILLS
                structured = category.name not in RANDOM_SKILLS
            elif self.family_sampler:
                requested = self.family_sampler(label, self.config.obstacle_count(category), self.random_generator)
                structured = requested != "random"
            else:
                structured = self.structured_fraction and self.random_generator.random() < self.structured_fraction
            if structured:
                from src.layouts import structured_layout
                if skill:
                    from src.curricula.skills import skill_layout
                    from src.layouts import feasible_route
                    for _ in range(100):
                        family, route, centers, radii = skill_layout(self.random_generator, self.config, category)
                        if feasible_route(route[0], route[-1], centers, radii, self.config):
                            break
                    else:
                        raise RuntimeError(f"No certified {category.name} layout")
                else:
                    family, route, centers, radii = structured_layout(self.random_generator, self.config, category, requested)
                self.load_layout(env_index, route[0], route[-1], centers, radii, category.noise_std)
                self.families[env_index] = family
            else:
                self.families[env_index] = category.name if skill else "random"
                for attempt in range(100):
                    self._sample_layout(int(env_index), category)
                    if not skill and not self.structured_fraction:
                        break
                    from src.layouts import has_clear_route, feasible_route
                    valid = self.obstacle_valid[env_index]
                    check = feasible_route if skill else has_clear_route
                    if skill and valid.sum() != self.config.obstacle_count(category):
                        continue
                    if check(self.positions[env_index], self.goal_positions[env_index],
                                       self.obstacle_centers[env_index, valid],
                                       self.obstacle_radii[env_index, valid], self.config):
                        break
                else:
                    raise RuntimeError("Could not certify a feasible random training layout")
            self.episode_labels[env_index] = label
            self.episode_category_names[env_index] = category.name
        indices = np.asarray(env_indices, dtype=int)
        if len(indices):
            self.previous_controls[indices] = 0
            self.step_counts[indices] = 0
            self.path_lengths[indices] = 0.0
            self.ever_violated[indices] = False
            self.episode_violating_steps[indices] = 0.0
            self.episode_violation_sum[indices] = 0.0
            self.episode_intervention_sum[indices] = 0.0
            self.observations[indices] = self._build_observations(indices)

    def _sample_layout(self, env_index, category):
        """Sample start, goal and obstacles of one sub-environment (same rules as CBFNavEnv._sample_layout).

        Args:
            env_index: int. Sub-environment to (re)generate.
            category: Category. Obstacle count, radius range and dynamics noise of the new episode.

        Returns:
            None. Writes the layout into the arrays at row env_index.

        Raises:
            ValueError: if the category needs more obstacles than self.max_obstacles.
        """
        config, random_generator, space_dim = self.config, self.random_generator, self.space_dim
        obstacle_count = config.obstacle_count(category)
        if obstacle_count > self.max_obstacles:
            raise ValueError(f"category '{category.name}' has {obstacle_count} obstacles, "
                             f"max_obstacles is {self.max_obstacles}")
        sampling_limit = self.half_world - 1.0
        start = random_generator.uniform(-sampling_limit, sampling_limit, space_dim)
        goal = random_generator.uniform(-sampling_limit, sampling_limit, space_dim)
        if config.randomize_start_goal:
            for _attempt in range(100):
                if np.linalg.norm(goal - start) >= config.min_start_goal_distance:
                    break
                goal = random_generator.uniform(-sampling_limit, sampling_limit, space_dim)
        else:
            start[0] = -sampling_limit
            goal[0] = sampling_limit

        # Rejection sampling of every obstacle (50 attempts each, evaluated at once); an obstacle whose
        # attempts all fail is dropped, exactly like the sequential loop of CBFNavEnv.
        attempts = 50
        radii = random_generator.uniform(*category.radius_range, size=(obstacle_count, attempts))
        centers = random_generator.uniform(-self.half_world, self.half_world,
                                           size=(obstacle_count, attempts, space_dim))
        clear_of_start = (np.linalg.norm(centers - start, axis=2) > radii + config.min_safety_distance + 1.0)
        clear_of_goal = (np.linalg.norm(centers - goal, axis=2) > radii + config.goal_radius + 1.0)
        acceptable = clear_of_start & clear_of_goal
        first_acceptable = acceptable.argmax(axis=1)
        keep = acceptable.any(axis=1)
        chosen_centers = centers[np.arange(obstacle_count), first_acceptable][keep]
        chosen_radii = radii[np.arange(obstacle_count), first_acceptable][keep]

        num_kept = len(chosen_radii)
        self.obstacle_centers[env_index] = 0.0
        self.obstacle_radii[env_index] = 0.0
        self.obstacle_valid[env_index] = False
        self.obstacle_centers[env_index, :num_kept] = chosen_centers
        self.obstacle_radii[env_index, :num_kept] = chosen_radii
        self.obstacle_valid[env_index, :num_kept] = True
        self.start_positions[env_index] = start
        self.goal_positions[env_index] = goal
        self.positions[env_index] = start
        self.noise_stds[env_index] = category.noise_std
        self.start_goal_distances[env_index] = float(np.linalg.norm(goal - start))

    def load_layout(self, env_index, start, goal, centers, radii, noise_std=0.0):
        """Overwrite one sub-environment with an explicit layout (used by tests to replay a CBFNavEnv layout).

        Args:
            env_index: int. Sub-environment to overwrite.
            start: np.ndarray, shape (space_dim,). Start (and current) position.
            goal: np.ndarray, shape (space_dim,). Goal position.
            centers: np.ndarray, shape (num_obstacles, space_dim). Obstacle centers.
            radii: np.ndarray, shape (num_obstacles,). Obstacle radii.
            noise_std: float. Dynamics noise standard deviation.

        Returns:
            None. Counters are reset and the observation of that row is rebuilt.
        """
        num_obstacles = len(radii)
        self.obstacle_centers[env_index] = 0.0
        self.obstacle_radii[env_index] = 0.0
        self.obstacle_valid[env_index] = False
        self.obstacle_centers[env_index, :num_obstacles] = centers
        self.obstacle_radii[env_index, :num_obstacles] = radii
        self.obstacle_valid[env_index, :num_obstacles] = True
        self.start_positions[env_index] = start
        self.goal_positions[env_index] = goal
        self.positions[env_index] = start
        self.noise_stds[env_index] = noise_std
        self.start_goal_distances[env_index] = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
        indices = np.array([env_index])
        self.previous_controls[indices] = 0
        self.step_counts[indices] = 0
        self.path_lengths[indices] = 0.0
        self.ever_violated[indices] = False
        self.episode_violating_steps[indices] = 0.0
        self.episode_violation_sum[indices] = 0.0
        self.episode_intervention_sum[indices] = 0.0
        self.observations[indices] = self._build_observations(indices)

    # -------------------------------------------------------------------- obs
    def _build_observations(self, env_indices):
        """Observation of the given sub-environments (same layout as CBFNavEnv._build_observation).

        Args:
            env_indices: np.ndarray of int. Rows to build.

        Returns:
            np.ndarray, shape (len(env_indices), observation_dim), float32: goal offset followed by
            [center offset, radius, surface distance] of the k nearest obstacles (scaled by world_size);
            missing obstacles are zeros with surface distance 1.0.
        """
        config, space_dim = self.config, self.space_dim
        num_rows, slots = len(env_indices), config.num_observed_obstacles
        relative_centers = self.obstacle_centers[env_indices] - self.positions[env_indices][:, None, :]
        radii = self.obstacle_radii[env_indices]
        valid = self.obstacle_valid[env_indices]
        surface_distances = np.where(valid, np.linalg.norm(relative_centers, axis=2) - radii, PADDING_BARRIER_VALUE)

        features = np.zeros((num_rows, slots, space_dim + 2))
        features[:, :, -1] = 1.0
        slots_available = min(slots, self.max_obstacles)
        if slots_available > 0:
            nearest = np.argsort(surface_distances, axis=1)[:, :slots_available]
            nearest_valid = np.take_along_axis(valid, nearest, axis=1)
            nearest_offsets = np.take_along_axis(relative_centers, nearest[:, :, None], axis=1)
            nearest_radii = np.take_along_axis(radii, nearest, axis=1)
            nearest_surface = np.take_along_axis(surface_distances, nearest, axis=1)
            world_size = config.world_size
            features[:, :slots_available, :space_dim] = np.where(
                nearest_valid[:, :, None], nearest_offsets / world_size, 0.0)
            features[:, :slots_available, space_dim] = np.where(nearest_valid, nearest_radii / world_size, 0.0)
            features[:, :slots_available, space_dim + 1] = np.where(
                nearest_valid, nearest_surface / world_size, 1.0)
        goal_offsets = (self.goal_positions[env_indices] - self.positions[env_indices]) / config.world_size
        parts = [goal_offsets, features.reshape(num_rows, -1)]
        if config.policy_memory:
            parts.append(self.previous_controls[env_indices])
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ----------------------------------------------------------------- barrier
    def _barrier_constraints(self):
        """Barrier values and gradients of every constraint (obstacles, then walls if enabled) for all envs.

        Args:
            None (uses the current positions and layouts).

        Returns:
            barrier_values: np.ndarray, shape (num_envs, C). h for every constraint; padded obstacles have a
                huge value so they are never active.
            barrier_gradients: np.ndarray, shape (num_envs, C, space_dim). Unit gradient of every h.
            clearances: np.ndarray, shape (num_envs,). Distance to the nearest obstacle surface (inf if none).
        """
        config = self.config
        offsets = self.positions[:, None, :] - self.obstacle_centers
        distances = np.linalg.norm(offsets, axis=2)
        surface_clearances = np.where(self.obstacle_valid, distances - self.obstacle_radii, np.inf)
        obstacle_values = np.where(self.obstacle_valid,
                                   distances - self.obstacle_radii - config.min_safety_distance,
                                   PADDING_BARRIER_VALUE)
        obstacle_gradients = offsets / np.maximum(distances, 1e-8)[:, :, None]
        values, gradients = [obstacle_values], [obstacle_gradients]
        if config.wall_barriers:
            wall_values = (np.concatenate([self.positions + self.half_world, self.half_world - self.positions],
                                          axis=1) - config.min_safety_distance)
            identity = np.eye(self.space_dim)
            wall_gradient_template = np.concatenate([identity, -identity], axis=0)
            values.append(wall_values)
            gradients.append(np.broadcast_to(wall_gradient_template,
                                             (self.num_envs,) + wall_gradient_template.shape))
        clearances = surface_clearances.min(axis=1) if self.max_obstacles > 0 else np.full(self.num_envs, np.inf)
        return np.concatenate(values, axis=1), np.concatenate(gradients, axis=1), clearances

    def _filter_controls(self, raw_controls, barrier_values, barrier_gradients):
        """CBF safety filter for all envs: cyclic projection onto every violated half-space, then speed clip.

        Args:
            raw_controls: np.ndarray, shape (num_envs, space_dim). Controls proposed by the policy.
            barrier_values: np.ndarray, shape (num_envs, C). From _barrier_constraints.
            barrier_gradients: np.ndarray, shape (num_envs, C, space_dim). From _barrier_constraints.

        Returns:
            np.ndarray, shape (num_envs, space_dim). Safe controls closest to the raw ones (same algorithm as
            cbf.filter_action_with_cbf, 20 sweeps maximum).
        """
        safe_controls = raw_controls.copy()
        num_constraints = barrier_values.shape[1]
        for _sweep in range(20):
            any_constraint_active = False
            for constraint_index in range(num_constraints):
                gradient = barrier_gradients[:, constraint_index, :]
                slack = (gradient * safe_controls).sum(axis=1) + self.config.cbf_alpha * barrier_values[:, constraint_index]
                violated = slack < 0.0
                if violated.any():
                    any_constraint_active = True
                    safe_controls -= (np.where(violated, slack, 0.0))[:, None] * gradient
            if not any_constraint_active:
                break
        norms = np.linalg.norm(safe_controls, axis=1)
        too_fast = norms > self.config.max_speed
        safe_controls[too_fast] *= (self.config.max_speed / norms[too_fast])[:, None]
        return safe_controls

    # ------------------------------------------------------------------- step
    def step(self, actions):
        """Advance every sub-environment by one time step (same pipeline as CBFNavEnv.step).

        Args:
            actions: np.ndarray, shape (num_envs, action_dim). Policy outputs, clipped to [-1, 1].

        Returns:
            observations: np.ndarray, shape (num_envs, observation_dim). Next observations; rows whose episode
                ended already hold the first observation of the next episode (auto-reset).
            rewards: np.ndarray, shape (num_envs,). Task reward + cbf_reward_weight * CBF reward
                (+ preference reward).
            terminated: np.ndarray of bool. Collision or goal reached.
            truncated: np.ndarray of bool. Time limit reached.
            info: dict of arrays with the keys of CBFNavEnv.step ("cbf_margin", "violation_magnitude",
                "intervention_magnitude", "clearance", "collided", "reached_goal", "safe_success",
                "executed_action", "task_reward", "cbf_reward") plus
                "terminal_observations" (np.ndarray, shape (num_envs, observation_dim): the observation reached
                at the end of a finished episode; meaningful only where terminated | truncated) and
                "finished_episodes" (list of dicts, one per finished episode: "env_index", "label",
                "category", "violation_rate", "violation_magnitude", "intervention_magnitude", "safe_success",
                "collided", "reached_goal", "steps").
        """
        config, space_dim = self.config, self.space_dim
        clipped_actions = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
        raw_controls = clipped_actions[:, :space_dim] * config.max_speed
        if config.adaptive_safety:
            preferred_margins = 0.5 * (clipped_actions[:, space_dim] + 1.0) * config.max_preferred_margin
        else:
            preferred_margins = np.zeros(self.num_envs)

        barrier_values, barrier_gradients, clearances_before = self._barrier_constraints()
        if barrier_values.shape[1] > 0:
            margins = (barrier_gradients * raw_controls[:, None, :]).sum(axis=2) + config.cbf_alpha * barrier_values
            min_cbf_margins = np.minimum(margins.min(axis=1), 10.0)
        else:
            min_cbf_margins = np.full(self.num_envs, 10.0)
        safe_controls = self._filter_controls(raw_controls, barrier_values, barrier_gradients)
        executed_controls = safe_controls if self.apply_filter else raw_controls
        intervention_magnitudes = ((raw_controls - safe_controls) ** 2).sum(axis=1)

        # Dynamics: x_dot = u + disturbance (noise only where the category has noise)
        previous_goal_distances = np.linalg.norm(self.goal_positions - self.positions, axis=1)
        disturbances = self.random_generator.normal(0.0, 1.0, (self.num_envs, space_dim)) * self.noise_stds[:, None]
        new_positions = self.positions + (executed_controls + disturbances) * config.time_step
        left_the_world = np.any(np.abs(new_positions) >= self.half_world, axis=1)
        new_positions = np.clip(new_positions, -self.half_world, self.half_world)
        self.path_lengths += np.linalg.norm(new_positions - self.positions, axis=1)
        self.positions = new_positions
        self.step_counts += 1

        goal_distances = np.linalg.norm(self.goal_positions - self.positions, axis=1)
        _values, _gradients, clearances = self._barrier_constraints()
        hit_wall = left_the_world & config.wall_barriers
        collided = (clearances < 0.0) | hit_wall
        reached_goal = goal_distances < config.goal_radius
        wall_clearances = (self.half_world - np.abs(self.positions)).min(axis=1)
        unsafe = clearances < config.min_safety_distance
        if config.wall_barriers:
            unsafe |= wall_clearances < config.min_safety_distance
        self.ever_violated |= unsafe
        terminated = collided | reached_goal
        truncated = (self.step_counts >= config.max_episode_steps) & ~terminated
        timed_out = truncated

        # Rewards (identical formulas to CBFNavEnv.step)
        executed_speeds = np.linalg.norm(executed_controls, axis=1)
        stall_speed = config.stall_speed_fraction * config.max_speed
        stall_penalties = np.where(
            reached_goal, 0.0,
            config.stall_penalty_weight * np.maximum(0.0, 1.0 - executed_speeds / stall_speed))
        task_rewards = (config.progress_reward_weight * (previous_goal_distances - goal_distances)
                        + config.goal_bonus * reached_goal
                        - config.collision_penalty * collided
                        + config.step_reward
                        - config.timeout_penalty * timed_out
                        - stall_penalties)
        cbf_rewards = (np.minimum(min_cbf_margins, 0.0)
                       + np.exp(-intervention_magnitudes / config.intervention_sigma ** 2) - 1.0)
        rewards = task_rewards + config.cbf_reward_weight * cbf_rewards
        if config.adaptive_safety:
            preference_slack = clearances - config.min_safety_distance - preferred_margins
            rewards = rewards + (config.preference_reward_weight * preferred_margins
                                 - config.preference_penalty_weight * np.maximum(0.0, -preference_slack) ** 2)

        rewards = rewards * config.reward_scale
        executed_actions = np.empty_like(clipped_actions)
        executed_actions[:, :space_dim] = executed_controls / config.max_speed
        if config.adaptive_safety:
            executed_actions[:, space_dim] = clipped_actions[:, space_dim]
        safe_success = reached_goal & ~collided & ~self.ever_violated

        self.episode_violating_steps += min_cbf_margins < 0
        self.episode_violation_sum += np.maximum(0.0, -min_cbf_margins)
        self.episode_intervention_sum += intervention_magnitudes

        self.previous_controls[:] = executed_actions[:, :space_dim]
        terminal_observations = self._build_observations(np.arange(self.num_envs))
        done = terminated | truncated
        finished_episodes = []
        for env_index in np.flatnonzero(done):
            steps = max(int(self.step_counts[env_index]), 1)
            finished_episodes.append({
                "family": self.families[env_index], "env_index": int(env_index), "label": self.episode_labels[env_index],
                "category": self.episode_category_names[env_index],
                "violation_rate": float(self.episode_violating_steps[env_index] / steps),
                "violation_magnitude": float(self.episode_violation_sum[env_index] / steps),
                "intervention_magnitude": float(self.episode_intervention_sum[env_index] / steps),
                "safe_success": float(safe_success[env_index]), "collided": bool(collided[env_index]),
                "timeout": bool(timed_out[env_index]),
                "goal_progress": float(np.clip(1. - goal_distances[env_index] /
                                               max(self.start_goal_distances[env_index], 1e-8), 0., 1.)),
                "reached_goal": bool(reached_goal[env_index]), "steps": steps})
        self.observations = terminal_observations.copy()
        if done.any():
            self.reset_envs(np.flatnonzero(done))

        info = {"cbf_margin": min_cbf_margins, "violation_magnitude": np.maximum(0.0, -min_cbf_margins),
                "intervention_magnitude": intervention_magnitudes, "clearance": clearances,
                "collided": collided, "reached_goal": reached_goal, "safe_success": safe_success,
                "executed_action": executed_actions, "task_reward": task_rewards,
                "cbf_reward": cbf_rewards, "terminal_observations": terminal_observations,
                "finished_episodes": finished_episodes}
        return self.observations.copy(), rewards, terminated, truncated, info
