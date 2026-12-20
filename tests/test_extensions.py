import unittest
import numpy as np
from src.layouts import structured_layout
from src.config import EnvConfig, paper_matched_env_config
from src.train_parallel import DEFAULT_DIFFICULTY_ANCHORS
from src.curricula.continuous_curriculum import interpolate_category
from src.vector_env import VectorizedCBFNavEnv
from src.env import CBFNavEnv


class Extensions(unittest.TestCase):
    def test_routes(self):
        rng = np.random.default_rng(45)
        for config in [EnvConfig(), paper_matched_env_config()]:
            families = set()
            for level in np.linspace(0, 1, 500):
                category = interpolate_category(level, DEFAULT_DIFFICULTY_ANCHORS)
                family, route, centers, radii = structured_layout(rng, config, category)
                families.add(family)
                self.assertEqual(len(radii), category.num_obstacles)
                self.assertLess(np.abs(route).max(), 5-config.min_safety_distance)
                for start, end in zip(route, route[1:]):
                    direction = end-start
                    t = np.clip((centers-start)@direction/(direction@direction),0,1)
                    distance = np.linalg.norm(centers-start-t[:,None]*direction,axis=1)
                    self.assertGreater((distance-radii).min(),config.min_safety_distance)
            self.assertEqual(families, {'gate','detour','trap'})

    def test_memory(self):
        config = EnvConfig(policy_memory=True, max_episode_steps=1)
        batch = VectorizedCBFNavEnv(config, num_envs=2)
        single = CBFNavEnv(config)
        obs, _ = single.reset(seed=25)
        np.testing.assert_equal(obs[-2:], 0)
        batch.load_layout(0, single.start_position, single.goal_position,
                          single.obstacle_centers, single.obstacle_radii)
        action = np.array([1.,1.])
        after, _, _, _, info = single.step(action)
        new, _, _, _, batch_info = batch.step(np.stack([action, action]))
        np.testing.assert_allclose(after[-2:], info['executed_action'])
        np.testing.assert_allclose(after, batch_info['terminal_observations'][0], atol=1e-6)
        np.testing.assert_equal(new[:, -2:], 0)
