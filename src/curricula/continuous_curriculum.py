"""Continuous-difficulty curriculum driven by LEARNABILITY (success-rate based), not by CBF statistics.

Why this exists (see archive/docs/DIAGNOSIS.md):
  * The old adaptive curriculum scores categories by CBF-violation statistics. Those are tiny and nearly equal
    across categories (score spread ~0.06), and its learning-progress term is mostly noise, so the sampling mix
    stays within a few points of uniform.
  * Five hand-made categories cannot express "slightly harder than what the policy masters now".

What it does:
  1. A single scalar difficulty d in [0, 1] is mapped to environment parameters by linear interpolation between an
     easiest and a hardest anchor (obstacle count, obstacle radius range, dynamics noise): d -> Category.
  2. The difficulty axis is split into `num_bins` bins. For every bin the recent success rate p is estimated.
  3. A bin gets weight  p * (1 - p)  (maximal at p = 0.5, zero when the bin is mastered or hopeless) - the
     'learnability' score. Probabilities = (1 - uniform_mix) * normalized weights + uniform_mix / num_bins.
  4. An episode draws a bin, then a CONTINUOUS difficulty uniformly inside it, and builds a fresh Category.

The class is pure NumPy and independent of the RL algorithm. In train.py replace `curriculum.sample(...)` by
`curriculum.sample_difficulty()` + `curriculum.category_for(difficulty)` and pass the result to
`train_env.reset(options={"category_spec": category})`; report the finished episode with `record_episode`.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.config import Category


@dataclass(frozen=True)
class DifficultyAnchors:
    """Environment parameters at the two ends of the difficulty axis.

    Attributes:
        easiest: Category. Parameters at difficulty 0.0.
        hardest: Category. Parameters at difficulty 1.0 (keep it feasible: see src/diagnostics/pool_analysis.py).
    """
    easiest: Category
    hardest: Category


def interpolate_category(difficulty, anchors, name="continuous"):
    """Map a scalar difficulty to a concrete Category by linear interpolation of every parameter.

    Args:
        difficulty: float in [0, 1]. 0 = anchors.easiest, 1 = anchors.hardest (values are clipped).
        anchors: DifficultyAnchors.
        name: str. Name given to the returned Category (shown in logs).

    Returns:
        Category with num_obstacles rounded to an int, radius_range and noise_std interpolated.
    """
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    easiest, hardest = anchors.easiest, anchors.hardest

    def blend(easy_value, hard_value):
        return easy_value + difficulty * (hard_value - easy_value)

    return Category(name=f"{name}_{difficulty:.2f}",
                    num_obstacles=int(round(blend(easiest.num_obstacles, hardest.num_obstacles))),
                    radius_range=(blend(easiest.radius_range[0], hardest.radius_range[0]),
                                  blend(easiest.radius_range[1], hardest.radius_range[1])),
                    noise_std=blend(easiest.noise_std, hardest.noise_std))


class LearnabilityCurriculum:
    """Samples a continuous difficulty, concentrating on bins whose success rate is neither ~0 nor ~1."""

    def __init__(self, anchors, num_bins=10, window_size=30, uniform_mix=0.2,
                 prior_successes=1.0, prior_failures=1.0, seed=0):
        """Args:
            anchors: DifficultyAnchors. Defines what difficulty 0 and 1 mean.
            num_bins: int. Number of equal-width difficulty bins.
            window_size: int. Most recent episodes kept per bin for the success estimate.
            uniform_mix: float in [0, 1]. Share of episodes sampled uniformly over bins (exploration and a
                guard against forgetting mastered difficulties).
            prior_successes: float. Pseudo-count of successes added to every bin (Beta prior); with the failure
                pseudo-count it makes unvisited bins look 50 % learnable so they get explored.
            prior_failures: float. Pseudo-count of failures added to every bin.
            seed: int. Seed of the sampling random generator.
        """
        self.anchors = anchors
        self.num_bins = num_bins
        self.uniform_mix = uniform_mix
        self.prior_successes = prior_successes
        self.prior_failures = prior_failures
        self.random_generator = np.random.default_rng(seed)
        self.outcome_windows = [deque(maxlen=window_size) for _ in range(num_bins)]

    def bin_of(self, difficulty):
        """Args:
            difficulty: float in [0, 1].

        Returns:
            int. Index of the difficulty bin that contains it (difficulty 1.0 falls into the last bin).
        """
        return min(int(np.clip(difficulty, 0.0, 1.0) * self.num_bins), self.num_bins - 1)

    def record_episode(self, difficulty, was_success):
        """Store the outcome of a finished training episode.

        Args:
            difficulty: float in [0, 1]. Difficulty the episode was generated with.
            was_success: bool or float. True if the episode counts as a success (here: safe goal reaching).

        Returns:
            None.
        """
        self.outcome_windows[self.bin_of(difficulty)].append(float(was_success))

    def estimated_success_rates(self):
        """Returns:
            np.ndarray, shape (num_bins,). Beta-prior-smoothed success rate per bin
            ((successes + prior_successes) / (episodes + prior_successes + prior_failures)).
        """
        success_counts = np.array([sum(window) for window in self.outcome_windows])
        episode_counts = np.array([len(window) for window in self.outcome_windows])
        return ((success_counts + self.prior_successes)
                / (episode_counts + self.prior_successes + self.prior_failures))

    def bin_probabilities(self):
        """Returns:
            np.ndarray, shape (num_bins,), sums to 1. Mixture of learnability-proportional and uniform
            probabilities; every bin keeps at least uniform_mix / num_bins.
        """
        success_rates = self.estimated_success_rates()
        learnability = success_rates * (1.0 - success_rates)
        if learnability.sum() <= 1e-12:
            learnability = np.ones(self.num_bins)
        return ((1.0 - self.uniform_mix) * learnability / learnability.sum()
                + self.uniform_mix / self.num_bins)

    def sample_difficulty(self):
        """Returns:
            float in [0, 1]. A bin is drawn from bin_probabilities(); the difficulty is uniform inside it.
        """
        chosen_bin = int(self.random_generator.choice(self.num_bins, p=self.bin_probabilities()))
        return float((chosen_bin + self.random_generator.random()) / self.num_bins)

    def category_for(self, difficulty):
        """Args:
            difficulty: float in [0, 1].

        Returns:
            Category built by interpolate_category(difficulty, self.anchors).
        """
        return interpolate_category(difficulty, self.anchors)
