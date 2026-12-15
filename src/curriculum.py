"""Curriculum controller: chooses which environment category to sample for each episode.

Modes:
  uniform  - random sampling baseline.
  fixed    - hand-designed schedule: the pool of categories grows easy -> hard with progress.
  adaptive - softmax over ABSOLUTE per-category scores, mixed with a per-category floor and
             smoothed over time (see Curriculum.update).
  static   - constant, user-given probabilities (e.g. the average mix an adaptive run ended up
             using: the "same sample mix" control).
  replay   - replays the probability schedule of a finished adaptive run over training progress
             (same mix AND same timing, but no feedback from the current policy).

Why the adaptive mode changed (old behaviour -> problem -> fix):
  * Scores were divided by their max over categories, so a category with violation rate 0.02 and
    one with 0.01 looked as different as 1.0 vs 0.5, and beta=3 then put almost all mass on one
    category. -> scores are absolute and beta defaults to 1.
  * Scoring by raw violation chases categories that stay hard no matter what (dense_noisy: the
    disturbance alone causes violations). -> default score is learning progress (how fast safe
    success is changing) plus a bonus for categories in the 0.3-0.7 success band, where training
    signal is most useful. 'violation' is kept as an option, without max-normalization.
  * Easy categories could drop to eta/N = 4% and be forgotten; probabilities jumped at every
    evaluation. -> every category keeps at least `category_floor` and the probabilities are an EMA.
"""
import csv
import os

import numpy as np

SCORE_MODES = ("progress_band", "progress", "band", "violation")


def _band_score(success, band_low, band_high):
    """Tent-shaped preference for intermediate success rates.

    Args:
        success: np.ndarray. Success estimates in [0, 1] (NaN = no data yet).
        band_low, band_high: floats. Scores are 1 inside [band_low, band_high] and fall
            linearly to 0 at success 0 and 1.

    Returns:
        np.ndarray in [0, 1] (0 where success is NaN).
    """
    success = np.asarray(success, dtype=float)
    below = np.clip(success / max(band_low, 1e-8), 0.0, 1.0)
    above = np.clip((1.0 - success) / max(1.0 - band_high, 1e-8), 0.0, 1.0)
    score = np.minimum(below, above)
    return np.where(np.isnan(success), 0.0, score)


class Curriculum:
    """Samples category indices according to the chosen curriculum mode."""

    def __init__(self, num_categories, mode="adaptive", score_mode="progress_band",
                 softmax_beta=1.0, category_floor=0.10, probability_smoothing=0.3,
                 fast_ema=0.3, slow_ema=0.05, progress_scale=0.1, max_progress_score=2.0,
                 band=(0.3, 0.7), violation_weights=(1.0, 1.0, 1.0),
                 static_probabilities=None, replay_schedule=None, seed=0):
        """Args:
            num_categories: int. Number of trainable categories N (held-out ones excluded).
            mode: "uniform", "fixed", "adaptive", "static" or "replay".
            score_mode: adaptive score, one of SCORE_MODES:
                progress_band - band(success) + learning progress (default),
                progress      - learning progress only,
                band          - band(success) only,
                violation     - w . (violation rate, violation magnitude, intervention), absolute.
            softmax_beta: float > 0. How strongly sampling favours high scores.
            category_floor: float. Minimum probability of every category (needs N * floor <= 1).
            probability_smoothing: float in (0, 1]. EMA step toward the new target distribution
                (1 = jump immediately, like the old code).
            fast_ema, slow_ema: floats. Step sizes of the fast / slow success averages; learning
                progress = |fast - slow| (absolute, so forgetting counts as progress too).
            progress_scale: float. Learning progress is divided by this (0.1 change in success
                -> score 1).
            max_progress_score: float. Cap of the learning-progress score.
            band: (low, high). Success band that gets the full band score.
            violation_weights: (w_v, w_m, w_c) for score_mode "violation".
            static_probabilities: sequence of N probabilities (mode "static").
            replay_schedule: list of (training_progress, probabilities) sorted by progress
                (mode "replay"); the last entry with progress <= current progress is used.
            seed: int. Seed of the sampling random generator.
        """
        assert mode in ("uniform", "fixed", "adaptive", "static", "replay")
        assert score_mode in SCORE_MODES
        assert num_categories * category_floor <= 1.0 + 1e-9, "category_floor too large"
        self.num_categories = num_categories
        self.mode = mode
        self.score_mode = score_mode
        self.softmax_beta = softmax_beta
        self.category_floor = category_floor
        self.probability_smoothing = probability_smoothing
        self.fast_ema, self.slow_ema = fast_ema, slow_ema
        self.progress_scale, self.max_progress_score = progress_scale, max_progress_score
        self.band = band
        self.violation_weights = violation_weights
        self.random_generator = np.random.default_rng(seed)

        self.success_fast = np.full(num_categories, np.nan)
        self.success_slow = np.full(num_categories, np.nan)
        self.learning_progress = np.zeros(num_categories)
        self.scores = np.zeros(num_categories)
        self.sampling_probabilities = np.full(num_categories, 1.0 / num_categories)

        if mode == "static":
            probabilities = np.asarray(static_probabilities, dtype=float)
            assert probabilities.shape == (num_categories,), "static_probabilities has the wrong length"
            self.sampling_probabilities = probabilities / probabilities.sum()
        if mode == "replay":
            assert replay_schedule, "replay mode needs a replay_schedule"
            self.replay_schedule = [(float(progress), np.asarray(probs, dtype=float) / np.sum(probs))
                                    for progress, probs in replay_schedule]
            self.sampling_probabilities = self.replay_schedule[0][1]

    # ------------------------------------------------------------------ adaptive
    def update(self, category_stats):
        """Update scores and sampling probabilities (adaptive mode only).

        Args:
            category_stats: list (length num_categories) of dicts with
                "success": safe-success rate in [0, 1] measured since the last update (NaN or a
                    missing key if the category had no episodes),
                "num_episodes": int, episodes behind "success" (0 = no data, category skipped),
                and for score_mode "violation": "violation_rate", "violation_magnitude",
                "intervention_magnitude".

        Returns:
            None. Updates success_fast / success_slow, learning_progress, scores and
            sampling_probabilities.
        """
        if self.mode != "adaptive":
            return
        for index, stats in enumerate(category_stats):
            success = stats.get("success", np.nan)
            if stats.get("num_episodes", 0) <= 0 or success is None or np.isnan(success):
                continue
            if np.isnan(self.success_fast[index]):
                self.success_fast[index] = self.success_slow[index] = success
            else:
                self.success_fast[index] += self.fast_ema * (success - self.success_fast[index])
                self.success_slow[index] += self.slow_ema * (success - self.success_slow[index])
        self.learning_progress = np.nan_to_num(np.abs(self.success_fast - self.success_slow))

        progress_score = np.minimum(self.learning_progress / self.progress_scale, self.max_progress_score)
        band_score = _band_score(self.success_fast, *self.band)
        if self.score_mode == "progress_band":
            self.scores = band_score + progress_score
        elif self.score_mode == "progress":
            self.scores = progress_score
        elif self.score_mode == "band":
            self.scores = band_score
        else:  # violation, absolute (no max-normalization)
            weight_rate, weight_magnitude, weight_intervention = self.violation_weights
            self.scores = np.array([
                weight_rate * stats.get("violation_rate", 0.0)
                + weight_magnitude * stats.get("violation_magnitude", 0.0)
                + weight_intervention * stats.get("intervention_magnitude", 0.0)
                for stats in category_stats])
        # Categories never measured keep a neutral score of 0.

        exp_scores = np.exp(self.softmax_beta * (self.scores - self.scores.max()))
        softmax = exp_scores / exp_scores.sum()
        target = self.category_floor + (1.0 - self.num_categories * self.category_floor) * softmax
        # A convex combination of distributions that respect the floor still respects it.
        self.sampling_probabilities = ((1.0 - self.probability_smoothing) * self.sampling_probabilities
                                       + self.probability_smoothing * target)
        self.sampling_probabilities /= self.sampling_probabilities.sum()

    # ------------------------------------------------------------------ sampling
    def current_probabilities(self, training_progress=0.0):
        """Distribution in effect at a given point of training (for logging and sampling).

        Args:
            training_progress: float in [0, 1].

        Returns:
            np.ndarray, shape (num_categories,).
        """
        if self.mode == "fixed":
            num_unlocked = min(self.num_categories, 1 + int(training_progress * self.num_categories))
            probabilities = np.zeros(self.num_categories)
            probabilities[:num_unlocked] = 1.0 / num_unlocked
            return probabilities
        if self.mode == "uniform":
            return np.full(self.num_categories, 1.0 / self.num_categories)
        if self.mode == "replay":
            probabilities = self.replay_schedule[0][1]
            for progress, scheduled in self.replay_schedule:
                if progress <= training_progress + 1e-12:
                    probabilities = scheduled
                else:
                    break
            self.sampling_probabilities = probabilities
            return probabilities
        return self.sampling_probabilities

    def sample(self, training_progress=0.0):
        """Sample the category index for the next episode.

        Args:
            training_progress: float in [0, 1]. Fraction of training completed (used by the
                "fixed" and "replay" modes).

        Returns:
            int. Index of the sampled category (0 <= index < num_categories).
        """
        if self.mode == "uniform":
            return int(self.random_generator.integers(self.num_categories))
        probabilities = self.current_probabilities(training_progress)
        return int(self.random_generator.choice(self.num_categories, p=probabilities))


# ====================================================================== mix-matched controls
def load_mix_from_run(run_directory, pool_names):
    """Read the category mix an earlier (adaptive) run actually trained on.

    Uses the per-update columns of <run_directory>/train_losses.csv written by train.py:
    episodes_<category> (episodes started in that update) and sampling_prob_<category>.

    Args:
        run_directory: str. Folder of the finished run (e.g. runs/experiments/dim2/cbf_adaptive/seed0).
        pool_names: list[str]. Category names of the training pool, in curriculum order.

    Returns:
        static_probabilities: np.ndarray, shape (N,). Fraction of all training episodes that
            came from each category (the "same overall mix").
        replay_schedule: list of (training_progress, probabilities), one per PPO update, where
            training_progress is the update's start as a fraction of all updates.
    """
    path = os.path.join(run_directory, "train_losses.csv")
    if not os.path.exists(path):
        raise SystemExit(f"--mix_from: {path} not found (train the adaptive run first)")
    with open(path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    missing = [name for name in pool_names if f"episodes_{name}" not in rows[0]]
    if missing:
        raise SystemExit(f"--mix_from: {path} has no episodes_* columns for {missing} "
                         "(it was written by an older train.py; re-run the adaptive run)")
    episode_counts = np.array([[float(row[f"episodes_{name}"]) for name in pool_names] for row in rows])
    static_probabilities = episode_counts.sum(0) / max(episode_counts.sum(), 1.0)
    num_updates = len(rows)
    replay_schedule = [(update_index / num_updates,
                        [float(row[f"sampling_prob_{name}"]) for name in pool_names])
                       for update_index, row in enumerate(rows)]
    return static_probabilities, replay_schedule
