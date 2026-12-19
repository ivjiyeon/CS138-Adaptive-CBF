"""The batched environment must reproduce CBFNavEnv exactly (run: python -m unittest discover tests)."""
import unittest

import numpy as np

from src.config import ALL_CATEGORIES, EnvConfig, paper_matched_env_config
from src.env import CBFNavEnv
from src.vector_env import VectorizedCBFNavEnv

NOISE_FREE_CATEGORY_INDICES = (0, 1, 2)   # sparse, medium, dense


def replay_through_both(config, layouts_seeds, category_indices, num_steps=300, action_scale=1.0):
    """Run the same layouts and the same action streams through CBFNavEnv and VectorizedCBFNavEnv.

    Args:
        config: EnvConfig used by both environments.
        layouts_seeds: list[int]. Reset seed of each single environment (one vector row per seed).
        category_indices: list[int]. Category index of each row (must be noise-free so both are deterministic).
        num_steps: int. Maximum number of steps.
        action_scale: float. Standard deviation of the random action added to a goal-seeking action.

    Returns:
        list of (row, step, name, single_value, vector_value) tuples for every compared quantity, plus the
        number of compared steps.
    """
    single_envs = [CBFNavEnv(config) for _ in layouts_seeds]
    space_dim = config.space_dim
    vector_env = VectorizedCBFNavEnv(config, num_envs=len(layouts_seeds), max_obstacles=40, seed=0)
    for row, (seed, category_index) in enumerate(zip(layouts_seeds, category_indices)):
        single_envs[row].reset(seed=seed, options={"category": category_index})
        env = single_envs[row]
        vector_env.load_layout(row, env.start_position, env.goal_position, env.obstacle_centers,
                               env.obstacle_radii, noise_std=env.category.noise_std)
    random_generator = np.random.default_rng(0)
    alive = [True] * len(layouts_seeds)
    comparisons, compared_steps = [], 0
    for step in range(num_steps):
        actions = np.zeros((len(layouts_seeds), vector_env.action_dim))
        for row, env in enumerate(single_envs):
            toward_goal = env.goal_position - env.position
            actions[row, :space_dim] = (toward_goal / np.linalg.norm(toward_goal)
                                        + action_scale * random_generator.normal(size=space_dim))
            if config.adaptive_safety:
                actions[row, space_dim] = random_generator.uniform(-1, 1)
        _obs, rewards, terminated, truncated, info = vector_env.step(actions)
        for row, env in enumerate(single_envs):
            if not alive[row]:
                continue
            observation, reward, single_terminated, single_truncated, single_info = env.step(actions[row])
            compared_steps += 1
            for name, single_value, vector_value in (
                    ("reward", reward, rewards[row]),
                    ("cbf_margin", single_info["cbf_margin"], info["cbf_margin"][row]),
                    ("intervention", single_info["intervention_magnitude"], info["intervention_magnitude"][row]),
                    ("clearance", single_info["clearance"], info["clearance"][row]),
                    ("terminated", float(single_terminated), float(terminated[row])),
                    ("truncated", float(single_truncated), float(truncated[row])),
                    ("safe_success", float(single_info["safe_success"]), float(info["safe_success"][row])),
                    ("collided", float(single_info["collided"]), float(info["collided"][row]))):
                comparisons.append((row, step, name, single_value, vector_value))
            comparisons.append((row, step, "observation", observation, info["terminal_observations"][row]))
            if single_terminated or single_truncated:
                alive[row] = False
        if not any(alive):
            break
    return comparisons, compared_steps


def assert_all_equal(test_case, comparisons):
    """Fail the test on the first quantity where the two environments disagree.

    Args:
        test_case: unittest.TestCase.
        comparisons: list from replay_through_both.

    Returns:
        None.
    """
    for row, step, name, single_value, vector_value in comparisons:
        np.testing.assert_allclose(vector_value, single_value, rtol=1e-5, atol=1e-5,
                                   err_msg=f"row {row} step {step} {name}")


class EquivalenceTests(unittest.TestCase):
    def test_project_config_matches_single_env(self):
        comparisons, compared_steps = replay_through_both(
            EnvConfig(), [11, 12, 13, 14, 15, 16], [0, 1, 2, 2, 1, 0])
        self.assertGreater(compared_steps, 300)
        assert_all_equal(self, comparisons)

    def test_unfiltered_execution_matches(self):
        comparisons, _ = replay_through_both(EnvConfig(apply_filter=False), [21, 22, 23, 24], [1, 2, 2, 1])
        assert_all_equal(self, comparisons)

    def test_paper_config_with_walls_and_random_start_goal_matches(self):
        comparisons, compared_steps = replay_through_both(
            paper_matched_env_config(), [31, 32, 33, 34, 35, 36], [0, 1, 2, 2, 1, 0], action_scale=1.5)
        self.assertGreater(compared_steps, 300)
        assert_all_equal(self, comparisons)

    def test_adaptive_safety_matches(self):
        comparisons, _ = replay_through_both(EnvConfig(adaptive_safety=True), [41, 42, 43], [1, 2, 2])
        assert_all_equal(self, comparisons)


    def test_3d_project_and_paper_configs_match(self):
        for config in (EnvConfig(space_dim=3, obstacle_count_scale=3.0),
                       paper_matched_env_config(space_dim=3, obstacle_count_scale=3.0)):
            comparisons, compared_steps = replay_through_both(config, [51, 52, 53, 54], [0, 1, 2, 2], action_scale=1.2)
            self.assertGreater(compared_steps, 100)
            assert_all_equal(self, comparisons)


class BehaviourTests(unittest.TestCase):
    def test_auto_reset_and_finished_episode_summaries(self):
        vector_env = VectorizedCBFNavEnv(EnvConfig(max_episode_steps=50), num_envs=8, seed=1)
        finished = []
        for _step in range(200):
            _obs, _rewards, terminated, truncated, info = vector_env.step(np.zeros((8, 2)))
            finished += info["finished_episodes"]
        self.assertGreaterEqual(len(finished), 8)                       # 50-step limit -> several resets per env
        self.assertTrue(all(episode["steps"] <= 50 for episode in finished))
        self.assertTrue(all(0.0 <= episode["violation_rate"] <= 1.0 for episode in finished))

    def test_walls_stop_an_unfiltered_robot_and_end_the_episode(self):
        config = paper_matched_env_config(apply_filter=False)
        vector_env = VectorizedCBFNavEnv(config, num_envs=1, seed=0)
        vector_env.load_layout(0, np.array([0.0, 0.0]), np.array([-4.0, -4.0]), np.zeros((0, 2)), np.zeros(0))
        collided = False
        for _step in range(80):
            _obs, _rewards, _terminated, _truncated, info = vector_env.step(np.array([[1.0, 0.0]]))
            if info["collided"][0]:
                collided = True
                break
        self.assertTrue(collided)

    def test_custom_category_sampler_sets_noise_and_label(self):
        from src.config import Category
        probe = Category("probe", 3, (0.5, 0.6), 0.25)
        vector_env = VectorizedCBFNavEnv(EnvConfig(), num_envs=4, max_obstacles=3,
                                         category_sampler=lambda env_index: (probe, 0.75))
        np.testing.assert_allclose(vector_env.noise_stds, 0.25)
        self.assertEqual(vector_env.episode_labels, [0.75] * 4)

    def test_too_many_obstacles_raises(self):
        from src.config import Category
        with self.assertRaises(ValueError):
            VectorizedCBFNavEnv(EnvConfig(), num_envs=1, max_obstacles=2,
                                category_sampler=lambda env_index: (Category("x", 5, (0.4, 0.5), 0.0), 0))


if __name__ == "__main__":
    unittest.main()
