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
BINS = 9
SIGNALS = ("safe_success", "reached_goal", "goal_progress", "timeout",
           "violation_rate", "violation_magnitude", "intervention_magnitude")


class StagedCurriculum:
    """Each tier spans three bins. Labels retain the stage generation at episode start."""

    def __init__(self, anchors, mode, seed, beta=1., exploration=.2, window=64):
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
        if generation == self.generation:
            self.pending.append(row)

    def _review(self):
        # Require fresh, non-overlapping evidence before changing stages.
        if len(self.pending) < self.pending.maxlen:
            return
        data = np.asarray(self.pending)
        self.pending.clear()
        self.last = data[:, :-1].mean(axis=0)
        self.last[4:] = np.average(data[:, 4:7], weights=data[:, -1], axis=0)
        safe, goal, progress, timeout, violations, _, intervention = self.last
        self.competence = .5*safe + .3*goal + .2*progress
        if self.mode != "adaptive":
            return
        ready = (self.competence >= .75 and safe >= .65 and timeout <= .20
                 and violations <= .20 and intervention <= .05)
        struggling = (self.competence < .50 or safe < .40 or timeout > .40
                      or violations > .35 or intervention > .10)
        direction = int(ready) - int(struggling)
        self.streak = self.streak + direction if self.streak*direction > 0 else direction
        if abs(self.streak) >= 2:
            self._set_stage(max(0, min(len(STAGES)-1, self.stage + direction)))
            self.streak = 0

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
        self._review()
        if self.mode == "fixed":
            self._set_stage(min(int(fraction*len(STAGES)), len(STAGES)-1))
        if self.mode == "uniform":
            self.probs = np.full(BINS, 1/BINS)
        else:
            self.probs = np.concatenate([
                mass*self._within_tier(self.history[3*i:3*i+3])
                for i, mass in enumerate(STAGES[self.stage])
            ])

    def log(self, env):
        data = dict(stage=self.stage, stage_changes=self.generation,
                    competence=self.competence, stage_streak=self.streak)
        data.update(zip(("review_"+k for k in SIGNALS), self.last))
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
