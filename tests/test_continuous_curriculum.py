"""Tests of the continuous learnability curriculum (pure NumPy; run: python -m unittest discover tests)."""
import unittest

import numpy as np

from src.config import Category
from src.curricula.continuous_curriculum import DifficultyAnchors, LearnabilityCurriculum, interpolate_category

ANCHORS = DifficultyAnchors(easiest=Category("easy", 2, (0.4, 0.8), 0.0),
                            hardest=Category("hard", 10, (0.8, 1.6), 0.3))


class InterpolationTests(unittest.TestCase):
    def test_endpoints_and_midpoint(self):
        easiest = interpolate_category(0.0, ANCHORS)
        hardest = interpolate_category(1.0, ANCHORS)
        midpoint = interpolate_category(0.5, ANCHORS)
        self.assertEqual((easiest.num_obstacles, hardest.num_obstacles, midpoint.num_obstacles), (2, 10, 6))
        self.assertAlmostEqual(midpoint.noise_std, 0.15)
        self.assertAlmostEqual(midpoint.radius_range[1], 1.2)

    def test_out_of_range_difficulty_is_clipped(self):
        self.assertEqual(interpolate_category(7.0, ANCHORS).num_obstacles, 10)


class SamplingTests(unittest.TestCase):
    def test_no_data_gives_uniform_probabilities(self):
        curriculum = LearnabilityCurriculum(ANCHORS, num_bins=5)
        np.testing.assert_allclose(curriculum.bin_probabilities(), np.full(5, 0.2))

    def test_probabilities_sum_to_one_and_respect_floor(self):
        curriculum = LearnabilityCurriculum(ANCHORS, num_bins=5, uniform_mix=0.25)
        for _ in range(100):
            curriculum.record_episode(0.1, True)    # bin 0 mastered
            curriculum.record_episode(0.9, False)   # bin 4 hopeless
        probabilities = curriculum.bin_probabilities()
        self.assertAlmostEqual(probabilities.sum(), 1.0)
        self.assertTrue(np.all(probabilities >= 0.25 / 5 - 1e-12))

    def test_mass_moves_to_the_learning_frontier(self):
        curriculum = LearnabilityCurriculum(ANCHORS, num_bins=5, window_size=200)
        outcomes_by_bin = {0: 1.0, 1: 0.95, 2: 0.5, 3: 0.05, 4: 0.0}   # mastered ... hopeless
        generator = np.random.default_rng(1)
        for bin_index, success_rate in outcomes_by_bin.items():
            for _ in range(200):
                curriculum.record_episode((bin_index + 0.5) / 5, generator.random() < success_rate)
        probabilities = curriculum.bin_probabilities()
        self.assertEqual(int(np.argmax(probabilities)), 2)
        self.assertGreater(probabilities[2], 2 * probabilities[0])
        self.assertGreater(probabilities[2], 2 * probabilities[4])

    def test_sampled_difficulty_is_continuous_and_in_range(self):
        curriculum = LearnabilityCurriculum(ANCHORS, num_bins=4, seed=3)
        difficulties = np.array([curriculum.sample_difficulty() for _ in range(500)])
        self.assertTrue(np.all((difficulties >= 0.0) & (difficulties <= 1.0)))
        self.assertGreater(len(np.unique(np.round(difficulties, 4))), 400)   # not a few discrete values


if __name__ == "__main__":
    unittest.main()
