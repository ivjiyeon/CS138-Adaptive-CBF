"""Matched continuous task generator for the three-arm curriculum experiment."""
from collections import deque

import numpy as np

from src.curricula.continuous_curriculum import interpolate_category

TIERS = ("easy", "medium", "hard")
STAGES = np.array([
    [1., 0., 0.],
    [.70, .30, 0.],
    [.40, .45, .15],
    [.20, .40, .40],
    [.15, .30, .55],
])
EXPLORATORY_STAGES = np.array([
    [.70, .20, .10],
    [.50, .35, .15],
    [.30, .45, .25],
    [.20, .35, .45],
    [.15, .30, .55],
])
# Extra early draws are exploration. Mastery follows the original frontier.
FRONTIER = (0, 1, 2, 2, 2)
BINS = 9
SIGNALS = ("safe_success", "reached_goal", "goal_progress", "timeout",
           "violation_rate", "violation_magnitude", "intervention_magnitude")


class StagedCurriculum:
    """Each tier spans three bins. Labels retain the stage generation at episode start."""

    def __init__(self, anchors, mode, seed, beta=None, exploration=.2, window=None, variant="v4"):
        if variant not in ("v1", "v2", "v3", "v4", "v5"):
            raise ValueError("Unknown staged curriculum variant")
        self.variant = variant
        if beta is None:
            beta = 3. if variant in ("v4", "v5") else 1.
        if window is None:
            window = 128 if variant in ("v4", "v5") else 64
        self.schedule = EXPLORATORY_STAGES if mode == "adaptive" and variant in ("v3","v4","v5") else STAGES
        self.promotion_window = deque(maxlen=2)
        self.pooled_timeout = np.nan
        self.reviews = self.probe_steps = self.probe_episode_steps = 0
        self.review_tier = self.review_stage = -1
        self.tier_metrics = np.full((3, len(SIGNALS)), np.nan)
        if mode not in ("uniform", "fixed", "adaptive"):
            raise ValueError("Staged pool supports uniform, fixed and adaptive")
        if window < 2 or not 0 <= exploration <= 1 or not np.isfinite(beta) or beta < 0:
            raise ValueError("Invalid stage window, exploration or softmax coefficient")
        self.anchors, self.mode = anchors, mode
        self.rng = np.random.default_rng(seed)
        self.beta, self.exploration = beta, exploration
        self.stage = -1 if mode == "uniform" else 0
        self.generation = 0
        self.history = [deque(maxlen=window) for _ in range(BINS)]
        self.pending = deque(maxlen=window)
        self.last = np.full(len(SIGNALS), np.nan)
        self.competence = np.nan
        self.streak = 0
        self.episodes = np.zeros(BINS, dtype=int)
        self.steps = np.zeros(BINS, dtype=int)
        self.update(0.)

    def sample(self):
        index = int(self.rng.choice(BINS, p=self.probs))
        level = (index + self.rng.random()) / BINS
        return interpolate_category(level, self.anchors), (index, self.generation)

    def record(self, episode):
        index, generation = episode["label"]
        self.episodes[index] += 1
        self.steps[index] += episode["steps"]
        row = tuple(float(episode[k]) for k in SIGNALS) + (episode["steps"],)
        self.history[index].append(row)
        if self.variant == "v1" and generation == self.generation:
            self.pending.append(row)

    @staticmethod
    def _summarize(data):
        # Equal weight for episode outcomes, pooled time steps for CBF signals.
        metrics = data[:, :-1].mean(axis=0)
        metrics[4:] = np.average(data[:, 4:7], weights=data[:, -1], axis=0)
        return metrics

    def review_batch(self, episodes, per_tier, vector_steps):
        """Accept exactly one terminal outcome from every assigned probe slot."""
        if self.variant == "v1":
            raise ValueError("V1 uses training completions")
        if per_tier < 1 or len(episodes) != 3*per_tier:
            raise ValueError("Incomplete stage review")
        ordered = sorted(episodes, key=lambda ep: ep["env_index"])
        if any(ep["env_index"] != i or ep["label"] != i//per_tier for i,ep in enumerate(ordered)):
            raise ValueError("Duplicate or misassigned review episode")
        data = np.array([[ep[k] for k in SIGNALS] + [ep["steps"]] for ep in ordered], dtype=float)
        if not np.isfinite(data).all() or np.any(data[:, -1] <= 0):
            raise ValueError("Invalid probe measurements")
        self.tier_metrics = np.stack([self._summarize(group) for group in np.split(data, 3)])
        self.probe_steps += vector_steps
        self.probe_episode_steps += int(data[:, -1].sum())
        self.reviews += 1
        self.review_stage = self.stage
        self.review_tier = FRONTIER[self.stage] if self.stage >= 0 else 2
        self.last = self.tier_metrics[self.review_tier]
        self._decide()

    def _decide(self):
        safe, goal, progress, timeout, violations, _, intervention = self.last
        self.competence = .5*safe + .3*goal + .2*progress
        if self.mode != "adaptive":
            return
        ready = (self.competence >= .75 and safe >= .65 and timeout <= .20
                 and violations <= .20 and intervention <= .05)
        struggling = (self.competence < .50 or safe < .40 or timeout > .40
                      or violations > .35 or intervention > .10)
        if self.variant != "v1":
            # A collapse on previously learned tiers blocks promotion.
            earlier = self.tier_metrics[:self.review_tier]
            struggling |= bool(np.any(earlier[:, 0] < .40) or np.any(earlier[:, 3] > .40))
        if self.variant == "v5":
            self._calibrated_decision(struggling)
            return
        direction = -1 if struggling else int(ready)
        self.streak = self.streak + direction if self.streak*direction > 0 else direction
        if abs(self.streak) >= 2:
            self._set_stage(max(0, min(len(STAGES)-1, self.stage + direction)))
            self.streak = 0

    def _calibrated_decision(self, struggling):
        """Pool equal-size cohorts from one stage visit, preserving per-review safety gates."""
        self.pooled_timeout = np.nan
        if struggling:
            self.promotion_window.clear()
            self.streak = min(0, self.streak) - 1
            if self.streak <= -2:
                self._set_stage(max(0, self.stage-1))
                self.streak = 0
            return
        self.streak = 0
        if self.last[4] > .20 or self.last[6] > .05:
            self.promotion_window.clear()
            return
        self.promotion_window.append(self.last.copy())
        self.streak = len(self.promotion_window)
        if self.streak < 2:
            return
        safe, goal, progress, timeout = np.mean(self.promotion_window, axis=0)[:4]
        self.pooled_timeout = timeout
        limit = .20 if self.review_tier == 0 else .25
        if .5*safe + .3*goal + .2*progress >= .75 and safe >= .65 and timeout <= limit:
            self._set_stage(min(len(STAGES)-1, self.stage+1))
            self.streak = 0
            self.promotion_window.clear()

    def _set_stage(self, stage):
        if stage != self.stage:
            self.generation += 1
            self.pending.clear()
            self.stage = stage

    def _within_tier(self, histories):
        # Proposal Eqs. 7–11. Pool per-step statistics, then normalize each
        # safety signal among sibling bins. Avoid penalizing unseen bins.
        if self.mode != "adaptive" or min(map(len, histories)) < 5:
            return np.full(3, 1/3)
        means = []
        for history in histories:
            rows = np.asarray(history)
            means.append(np.average(rows[:, 4:7], axis=0, weights=rows[:, -1]))
        means = np.asarray(means)
        scaled = means / np.maximum(means.max(axis=0), 1e-8)
        scores = scaled.mean(axis=1)
        weights = np.exp(self.beta*(scores - scores.max()))
        return (1-self.exploration)*weights/weights.sum() + self.exploration/3

    def update(self, fraction):
        if self.variant == "v1" and len(self.pending) == self.pending.maxlen:
            self.last = self._summarize(np.asarray(self.pending))
            self.pending.clear()
            self._decide()
        if self.mode == "fixed":
            self._set_stage(min(int(fraction*len(STAGES)), len(STAGES)-1))
        if self.mode == "uniform":
            self.probs = np.full(BINS, 1/BINS)
        else:
            self.probs = np.concatenate([
                mass*self._within_tier(self.history[3*i:3*i+3])
                for i, mass in enumerate(self.schedule[self.stage])
            ])

    def log(self, env):
        data = dict(stage=self.stage, stage_changes=self.generation,
                    competence=self.competence, stage_streak=self.streak)
        data.update(zip(("review_"+k for k in SIGNALS), self.last))
        if self.variant == "v5":
            data["review_pooled_timeout"] = self.pooled_timeout
        if self.variant != "v1":
            data.update(review_count=self.reviews, review_stage=self.review_stage, review_tier=self.review_tier,
                        probe_steps=self.probe_steps, probe_episode_steps=self.probe_episode_steps,
                        stage_beta=self.beta, stage_window=self.history[0].maxlen,
                        variant_id=int(self.variant[1:]))
            for name, values in zip(TIERS, self.tier_metrics):
                data.update(zip((f"probe_{name}_{k}" for k in SIGNALS), values))
        steps = self.steps.copy()
        for (index, _), count in zip(env.episode_labels, env.step_counts):
            steps[index] += count
        for i, mass in enumerate(self.probs.reshape(3,3).sum(axis=1)):
            data["prob_"+TIERS[i]] = mass
        for i, prob in enumerate(self.probs):
            data[f"sampling_prob_difficulty_bin{i}"] = prob
            data[f"steps_difficulty_bin{i}"] = steps[i]
            data[f"episodes_difficulty_bin{i}"] = self.episodes[i]
        return data
