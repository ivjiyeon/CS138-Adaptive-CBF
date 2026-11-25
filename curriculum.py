"""Curriculum controller: chooses which environment category to sample for each episode.

Modes:
  uniform  - random sampling baseline.
  fixed    - hand-designed schedule: the pool of categories grows easy -> hard with progress.
  adaptive - Eqs. 10-11: softmax over safety-based difficulty scores + uniform exploration.
"""
import numpy as np


class Curriculum:
    """Samples category indices according to the chosen curriculum mode."""

    def __init__(self, num_categories, mode="adaptive", metric_weights=(1.0, 1.0, 1.0),
                 softmax_beta=3.0, uniform_exploration=0.2, seed=0):
        """Args:
            num_categories: int. Number of trainable categories N (held-out ones excluded).
            mode: "uniform", "fixed" or "adaptive".
            metric_weights: (w_v, w_m, w_c) weights of violation rate, violation magnitude and
                intervention magnitude in the difficulty score (Eq. 10).
            softmax_beta: float > 0. How strongly sampling favours difficult categories (Eq. 11).
            uniform_exploration: float in [0, 1]. eta in Eq. 11; probability mass spread uniformly
                so easy categories are never ignored.
            seed: int. Seed of the sampling random generator.
        """
        assert mode in ("uniform", "fixed", "adaptive")
        self.num_categories = num_categories
        self.mode = mode
        self.metric_weights = metric_weights
        self.softmax_beta = softmax_beta
        self.uniform_exploration = uniform_exploration
        self.random_generator = np.random.default_rng(seed)
        self.difficulty_scores = np.zeros(num_categories)
        self.sampling_probabilities = np.full(num_categories, 1.0 / num_categories)

    @staticmethod
    def _normalize_by_max(values):
        """Args:
            values: np.ndarray, shape (num_categories,). Non-negative metric values.

        Returns:
            np.ndarray, same shape, divided by the maximum (so entries lie in [0, 1]).
        """
        return values / (values.max() + 1e-8)

    def update(self, category_metrics):
        """Recompute difficulty scores and sampling probabilities from unfiltered evaluation.

        Only has an effect in "adaptive" mode.

        Args:
            category_metrics: list of dicts (length num_categories), one per category, each with
                "violation_rate" (Eq. 7), "violation_magnitude" (Eq. 8) and
                "intervention_magnitude" (Eq. 9).

        Returns:
            None. Updates self.difficulty_scores (Eq. 10) and self.sampling_probabilities (Eq. 11).
        """
        if self.mode != "adaptive":
            return
        violation_rates = np.array([metrics["violation_rate"] for metrics in category_metrics])
        violation_magnitudes = np.array([metrics["violation_magnitude"] for metrics in category_metrics])
        intervention_magnitudes = np.array([metrics["intervention_magnitude"] for metrics in category_metrics])

        weight_rate, weight_magnitude, weight_intervention = self.metric_weights
        self.difficulty_scores = (weight_rate * self._normalize_by_max(violation_rates)
                                  + weight_magnitude * self._normalize_by_max(violation_magnitudes)
                                  + weight_intervention * self._normalize_by_max(intervention_magnitudes))

        # Subtracting the max before exp() keeps the softmax numerically stable.
        exp_scores = np.exp(self.softmax_beta * (self.difficulty_scores - self.difficulty_scores.max()))
        self.sampling_probabilities = ((1 - self.uniform_exploration) * exp_scores / exp_scores.sum()
                                       + self.uniform_exploration / self.num_categories)

    def sample(self, training_progress=0.0):
        """Sample the category index for the next episode.

        Args:
            training_progress: float in [0, 1]. Fraction of training completed (used only by
                the "fixed" mode to decide how many categories are unlocked).

        Returns:
            int. Index of the sampled category (0 <= index < num_categories).
        """
        if self.mode == "uniform":
            return int(self.random_generator.integers(self.num_categories))
        if self.mode == "fixed":
            num_unlocked = min(self.num_categories, 1 + int(training_progress * self.num_categories))
            return int(self.random_generator.integers(num_unlocked))
        return int(self.random_generator.choice(self.num_categories, p=self.sampling_probabilities))
