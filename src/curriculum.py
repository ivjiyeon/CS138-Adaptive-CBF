"""Curriculum controller: chooses which environment category to sample for each episode.

Modes:
  uniform  - random sampling baseline.
  fixed    - hand-designed schedule: categories unlock easy -> hard; the newest one is sampled more.
  adaptive - gradually narrows focus from all categories to the hardest categories, using a softmax
             over safety-based difficulty + learning progress while preserving a probability floor
             for every category.

Why the adaptive mode differs from the first version (see the analysis of results/):
  * scores were normalised by the maximum over categories, so one category always scored 1 even if
    all were easy; scores are now ABSOLUTE (fixed reference scales);
  * with softmax_beta=3 and scores up to 3 the sampling ratio reached exp(9); the default beta is 1;
  * the easiest categories were sampled only 4% of the time (forgetting); each category now keeps
    at least `min_probability_per_category`;
  * difficulty alone keeps chasing categories that never become learnable; a learning-progress
    term rewards categories whose success rate is currently changing;
  * probabilities swung between updates because of noisy 10-episode estimates; they are now
    smoothed with an exponential moving average.
"""
from collections import deque

import numpy as np


class CategoryStatistics:
    """Sliding-window statistics of finished TRAINING episodes, one window per category.

    They are free (no extra simulation) and are available after every PPO update, so the
    curriculum can react 10x more often than with periodic evaluation episodes.
    """

    def __init__(self, num_categories, window_size=20):
        """Args:
            num_categories: int. Number of categories in the training pool.
            window_size: int. Number of most recent episodes kept per category.
        """
        self.windows = [deque(maxlen=window_size) for _ in range(num_categories)]

    def record_episode(self, category_position, episode_summary):
        """Store one finished episode.

        Args:
            category_position: int. Position of the category in the training pool.
            episode_summary: dict with "violation_rate" (fraction of steps whose raw action
                violated the CBF condition), "violation_magnitude" (mean per step),
                "intervention_magnitude" (mean per step) and "safe_success" (0/1).

        Returns:
            None.
        """
        self.windows[category_position].append(episode_summary)

    def num_episodes(self, category_position):
        """Args:
            category_position: int. Position of the category in the training pool.

        Returns:
            int. Number of episodes currently stored for that category.
        """
        return len(self.windows[category_position])

    def summary(self, category_position):
        """Args:
            category_position: int. Position of the category in the training pool.

        Returns:
            dict with the same four keys as record_episode (window means), or None if the window is empty.
        """
        window = self.windows[category_position]
        if not window:
            return None
        return {key: float(np.mean([episode[key] for episode in window])) for key in window[0]}


class Curriculum:
    """Samples category positions according to the chosen curriculum mode."""

    def __init__(self, num_categories, mode="adaptive", metric_weights=(1.0, 0.5, 0.5),
                 metric_scales=(1.0, 0.1, 0.2), progress_weight=1.0, softmax_beta=1.0,
                 min_probability_per_category=0.10, probability_smoothing=0.5,
                 success_smoothing=0.3, uniform_exploration=None,
                 fixed_unlock_fraction=0.6, fixed_newest_weight=2.0, seed=0):
        """Args:
            num_categories: int. Number of trainable categories N (held-out ones excluded).
            mode: "uniform", "fixed" or "adaptive".
            metric_weights: (w_rate, w_magnitude, w_intervention) weights of the three safety
                metrics in the difficulty score (Eq. 10).
            metric_scales: reference values that divide the three metrics before clipping to [0, 1].
                Absolute scales replace the old max-normalisation. Defaults match the typical
                range of the unfiltered policy (violation rate is already in [0, 1]).
            progress_weight: float. Weight of the learning-progress term (0 disables it).
            softmax_beta: float > 0. Sharpness of the softmax over scores (Eq. 11).
            min_probability_per_category: float. Hard floor of every category's sampling
                probability; must satisfy N * floor <= 1.
            probability_smoothing: float in [0, 1). Fraction of the OLD probabilities kept at each update.
            success_smoothing: float in (0, 1]. EMA factor for the per-category success rate used
                to measure learning progress.
            uniform_exploration: float or None. Legacy option; if given it overrides the floor with
                uniform_exploration / N.
            fixed_unlock_fraction: float in (0, 1]. In "fixed" mode all categories are unlocked
                once this fraction of training is done (stages are equally long before that).
            fixed_newest_weight: float >= 1. In "fixed" mode the newest unlocked category is sampled
                with this relative weight (older ones have weight 1), so hard categories are not starved.
            seed: int. Seed of the sampling random generator.
        """
        assert mode in ("uniform", "fixed", "adaptive")
        self.num_categories = num_categories
        self.mode = mode
        self.metric_weights = np.asarray(metric_weights, dtype=float)
        self.metric_scales = np.asarray(metric_scales, dtype=float)
        self.progress_weight = progress_weight
        self.softmax_beta = softmax_beta
        self.floor = (uniform_exploration / num_categories if uniform_exploration is not None
                      else min_probability_per_category)
        assert num_categories * self.floor <= 1.0 + 1e-9, "probability floor too large"
        self.probability_smoothing = probability_smoothing
        self.success_smoothing = success_smoothing
        self.fixed_unlock_fraction = fixed_unlock_fraction
        self.fixed_newest_weight = fixed_newest_weight
        self.random_generator = np.random.default_rng(seed)
        self.difficulty_scores = np.zeros(num_categories)
        self.learning_progress = np.zeros(num_categories)
        self.success_ema = np.full(num_categories, np.nan)
        self.sampling_probabilities = np.full(num_categories, 1.0 / num_categories)
        self.focus_size = num_categories

    def update(self, category_metrics, training_progress=0.0):
        """Recompute difficulty scores and sampling probabilities. Only active in "adaptive" mode.

        score_i = sum_k w_k * clip(metric_k_i / scale_k, 0, 1)  +  progress_weight * progress_i
        progress_i = clip(|EMA_t(success_i) - EMA_{t-1}(success_i)| / 0.05, 0, 1)
        The focus narrows from N categories to 1 in N equal training stages. The remaining probability
        mass after reserving the per-category floor is distributed by softmax over the hardest
        `focus_size` categories. Probabilities are then smoothed over time.

        Args:
            category_metrics: list of dicts (length num_categories) with "violation_rate" (Eq. 7),
                "violation_magnitude" (Eq. 8), "intervention_magnitude" (Eq. 9) and, optionally,
                "safe_success" (needed for the learning-progress term).
            training_progress: float in [0, 1]. Fraction of training completed; determines the
                current adaptive focus stage.

        Returns:
            None. Updates difficulty_scores, learning_progress and sampling_probabilities.
        """
        if self.mode != "adaptive":
            return
        progress = float(np.clip(training_progress, 0.0, 1.0))
        completed_stages = min(int(progress * self.num_categories), self.num_categories - 1)
        self.focus_size = self.num_categories - completed_stages
        metric_matrix = np.array([[metrics["violation_rate"], metrics["violation_magnitude"],
                                   metrics["intervention_magnitude"]] for metrics in category_metrics])
        scaled_metrics = np.clip(metric_matrix / self.metric_scales[None, :], 0.0, 1.0)
        difficulty = scaled_metrics @ self.metric_weights

        if all("safe_success" in metrics for metrics in category_metrics):
            current_success = np.array([metrics["safe_success"] for metrics in category_metrics], dtype=float)
            previous_ema = self.success_ema.copy()
            is_first = np.isnan(previous_ema)
            self.success_ema = np.where(
                is_first, current_success,
                (1 - self.success_smoothing) * np.nan_to_num(previous_ema) + self.success_smoothing * current_success)
            self.learning_progress = np.where(
                is_first, 0.0, np.clip(np.abs(self.success_ema - np.nan_to_num(previous_ema)) / 0.05, 0.0, 1.0))
        self.difficulty_scores = difficulty + self.progress_weight * self.learning_progress

        # Randomize exact score ties so category index does not determine the focus.
        tie_breakers = self.random_generator.random(self.num_categories)
        ranking = np.lexsort((tie_breakers, self.difficulty_scores))
        focus_indices = ranking[-self.focus_size:]

        # Subtracting the max before exp() keeps the softmax numerically stable.
        focus_scores = self.softmax_beta * self.difficulty_scores[focus_indices]
        exp_scores = np.exp(focus_scores - focus_scores.max())
        target_probabilities = np.full(self.num_categories, self.floor)
        remaining_probability = 1.0 - self.num_categories * self.floor
        target_probabilities[focus_indices] += remaining_probability * exp_scores / exp_scores.sum()
        self.sampling_probabilities = (self.probability_smoothing * self.sampling_probabilities
                                       + (1.0 - self.probability_smoothing) * target_probabilities)

    def fixed_probabilities(self, training_progress):
        """Sampling distribution of the "fixed" schedule at a given training progress.

        Args:
            training_progress: float in [0, 1]. Fraction of training completed.

        Returns:
            np.ndarray, shape (num_categories,), sums to 1. Categories beyond the number unlocked
            so far get probability 0; the newest unlocked category has weight fixed_newest_weight.
        """
        stage_progress = min(1.0, training_progress / self.fixed_unlock_fraction)
        num_unlocked = min(self.num_categories, 1 + int(stage_progress * self.num_categories))
        weights = np.zeros(self.num_categories)
        weights[:num_unlocked] = 1.0
        weights[num_unlocked - 1] = self.fixed_newest_weight if num_unlocked > 1 else 1.0
        return weights / weights.sum()

    def sample(self, training_progress=0.0):
        """Sample the category position for the next episode.

        Args:
            training_progress: float in [0, 1]. Fraction of training completed (used only by "fixed").

        Returns:
            int. Position of the sampled category (0 <= position < num_categories).
        """
        if self.mode == "uniform":
            return int(self.random_generator.integers(self.num_categories))
        if self.mode == "fixed":
            probabilities = self.fixed_probabilities(training_progress)
            return int(self.random_generator.choice(self.num_categories, p=probabilities))
        return int(self.random_generator.choice(self.num_categories, p=self.sampling_probabilities))

    def fixed_mix_over_training(self, resolution=10_000):
        """Average share of each category over the whole run in "fixed" mode (for reporting).

        Args:
            resolution: int. Number of progress points used for the numerical integral.

        Returns:
            np.ndarray, shape (num_categories,), sums to 1.
        """
        return np.mean([self.fixed_probabilities(progress)
                        for progress in np.linspace(0.0, 1.0, resolution, endpoint=False)], axis=0)
