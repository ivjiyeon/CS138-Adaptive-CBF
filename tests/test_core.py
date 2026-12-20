"""Regression tests for the fixes made after the analysis of results/ (run: python -m unittest discover tests)."""
import unittest

import numpy as np

from src.agent import PPOAgent, RunningNormalizer
from src.config import ALL_CATEGORIES, EnvConfig
from src.curricula.curriculum import Curriculum
from src.env import CBFNavEnv


class NormalizerTests(unittest.TestCase):
    def test_constant_padded_slots_are_not_amplified(self):
        """A feature that was constant in training must not explode when it starts to vary."""
        normalizer = RunningNormalizer(observation_dim=3)
        constant_batch = np.zeros((1000, 3))
        normalizer.update(constant_batch)
        normalized = normalizer(np.array([0.3, 0.3, 0.3]))
        self.assertTrue(np.all(np.abs(normalized) <= 3.5), normalized)   # was clipped to +-10 before the fix


class AgentMaskTests(unittest.TestCase):
    def test_masked_entries_do_not_change_the_action(self):
        """Hidden observation entries must have no influence on the policy output."""
        agent = PPOAgent(observation_dim=6, action_dim=2)
        agent.set_observation_mask([1, 1, 1, 1, 0, 0])
        base_observation = np.array([0.1, 0.2, 0.3, 0.4, 0.0, 0.0])
        changed_observation = np.array([0.1, 0.2, 0.3, 0.4, 5.0, -7.0])
        action_a, _, _ = agent.select_action(base_observation, deterministic=True)
        action_b, _, _ = agent.select_action(changed_observation, deterministic=True)
        np.testing.assert_allclose(action_a, action_b)


class ReportTests(unittest.TestCase):
    def test_experiments_report_contains_tables_and_differences(self):
        """The experiments report is built from final-evaluation rows of several seeds."""
        from src.legacy.report import build_experiments_report
        metric_names = ["violation_rate", "near_obstacle_share", "violation_rate_near", "episode_violation_rate",
                        "violation_magnitude", "intervention_magnitude", "collision_rate", "goal_rate",
                        "timeout_rate", "safe_success", "path_efficiency"]
        random_generator = np.random.default_rng(0)

        def synthetic_rows(base_value):
            rows = []
            for category in ALL_CATEGORIES:
                for filter_state in ("off", "on"):
                    row = {"category": category.name, "split": "heldout" if category.name.startswith("heldout")
                           else "seen", "filter": filter_state}
                    row.update({name: base_value + 0.02 * random_generator.normal() for name in metric_names})
                    rows.append(row)
            return rows

        runs_by_method = {"cbf": [{"seed": f"seed{seed_index}", "final_rows": synthetic_rows(0.5)} for seed_index in range(3)],
                          "cbf_adaptive": [{"seed": f"seed{seed_index}", "final_rows": synthetic_rows(0.6)} for seed_index in range(3)]}
        report = "\n".join(build_experiments_report(runs_by_method, "does_not_exist", 2))
        self.assertIn("## 2. Difference to the reference", report)
        self.assertIn("CBF-RL + adaptive curriculum", report)
        self.assertIn("p=", report)


class WarmStartTests(unittest.TestCase):
    def test_initialize_from_checkpoint_copies_weights_and_caps_the_count(self):
        """Stage 2 of the protocol starts from the stage-1 weights and observation statistics."""
        import os
        import tempfile
        source_agent = PPOAgent(observation_dim=6, action_dim=2)
        source_agent.observation_normalizer.update(np.random.default_rng(0).normal(size=(5000, 6)))
        with tempfile.TemporaryDirectory() as folder:
            checkpoint_path = os.path.join(folder, "model.pt")
            source_agent.save(checkpoint_path)
            target_agent = PPOAgent(observation_dim=6, action_dim=2)
            target_agent.initialize_from_checkpoint(checkpoint_path, normalizer_count_cap=1000)
        observation = np.full(6, 0.3)
        source_action, _, _ = source_agent.select_action(observation, deterministic=True)
        target_source_normalizer_count = target_agent.observation_normalizer.count
        self.assertEqual(target_source_normalizer_count, 1000)
        np.testing.assert_allclose(target_agent.observation_normalizer.mean, source_agent.observation_normalizer.mean)
        for source_parameter, target_parameter in zip(source_agent.actor_critic.parameters(),
                                                      target_agent.actor_critic.parameters()):
            self.assertTrue(np.allclose(source_parameter.detach().numpy(), target_parameter.detach().numpy()))


class EnvironmentTests(unittest.TestCase):
    def test_path_efficiency_never_exceeds_one(self):
        """Straight-line driving to the goal must give an efficiency of at most 1."""
        env = CBFNavEnv(EnvConfig(apply_filter=False), ALL_CATEGORIES)
        observation, _ = env.reset(seed=3, options={"category": 0})
        for _ in range(env.config.max_episode_steps):
            direction = env.goal_position - env.position
            action = direction / np.linalg.norm(direction)
            observation, _, terminated, truncated, info = env.step(action)
            self.assertLessEqual(info["path_efficiency"], 1.0 + 1e-9)
            if terminated or truncated:
                break
        self.assertEqual(info["executed_action"].shape, env.action_space.shape)

    def test_obstacle_count_scale(self):
        """obstacle_count_scale multiplies the number of generated obstacles."""
        env = CBFNavEnv(EnvConfig(obstacle_count_scale=3.0), ALL_CATEGORIES)
        env.reset(seed=0, options={"category": 0})        # sparse: 2 obstacles -> 6
        self.assertGreaterEqual(len(env.obstacle_radii), 5)


class CurriculumTests(unittest.TestCase):
    def test_adaptive_focus_narrows_and_preserves_every_category_floor(self):
        """Adaptive focus narrows from all categories to the worst one without starving replay."""
        curriculum = Curriculum(5, "adaptive", min_probability_per_category=0.1,
                                probability_smoothing=0.0)
        metrics = [
            dict(violation_rate=index * 0.2, violation_magnitude=0.0,
                 intervention_magnitude=0.0, safe_success=0.5)
            for index in range(5)
        ]

        for progress, expected_focus_size in ((0.0, 5), (0.2, 4), (0.4, 3), (0.6, 2), (0.8, 1)):
            curriculum.update(metrics, training_progress=progress)
            self.assertEqual(curriculum.focus_size, expected_focus_size)
            self.assertAlmostEqual(curriculum.sampling_probabilities.sum(), 1.0)
            self.assertGreaterEqual(curriculum.sampling_probabilities.min(), 0.1 - 1e-9)

        self.assertAlmostEqual(curriculum.sampling_probabilities[0], 0.1)
        self.assertAlmostEqual(curriculum.sampling_probabilities[1], 0.1)
        self.assertAlmostEqual(curriculum.sampling_probabilities[2], 0.1)
        self.assertAlmostEqual(curriculum.sampling_probabilities[3], 0.1)
        self.assertGreater(curriculum.sampling_probabilities[4], 0.1)

    def test_probabilities_sum_to_one_and_respect_the_floor(self):
        """Adaptive probabilities always sum to 1 and never drop below the floor."""
        curriculum = Curriculum(5, "adaptive", min_probability_per_category=0.1)
        hard_everywhere = [dict(violation_rate=0.4, violation_magnitude=0.3, intervention_magnitude=0.5,
                                safe_success=0.1)] * 4
        easy_category = [dict(violation_rate=0.0, violation_magnitude=0.0, intervention_magnitude=0.0,
                              safe_success=1.0)]
        for _ in range(50):
            curriculum.update(easy_category + hard_everywhere)
        self.assertAlmostEqual(curriculum.sampling_probabilities.sum(), 1.0)
        self.assertGreaterEqual(curriculum.sampling_probabilities.min(), 0.1 - 1e-9)

    def test_all_easy_stays_uniform(self):
        """With absolute scores, five equally easy categories must not collapse onto one."""
        curriculum = Curriculum(5, "adaptive")
        easy = [dict(violation_rate=0.01, violation_magnitude=0.001, intervention_magnitude=0.01,
                     safe_success=0.95)] * 5
        for _ in range(20):
            curriculum.update(easy)
        np.testing.assert_allclose(curriculum.sampling_probabilities, 0.2, atol=1e-6)

    def test_fixed_schedule_does_not_starve_hard_categories(self):
        """The new fixed schedule gives the hardest category a sizeable share (the old one gave 4%)."""
        mix = Curriculum(5, "fixed").fixed_mix_over_training()
        self.assertGreater(mix[-1], 0.12)
        self.assertAlmostEqual(mix.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
