"""Factorized continuous curriculum with conditional layout sampling."""
from collections import deque
import numpy as np
from src.config import Category
from src.curricula.continuous_curriculum import interpolate_category

FAMILIES = ('random', 'gate', 'detour', 'trap')
# Keep the historical difficulty column prefix for count-axis plots.
AXES = ('difficulty', 'radius', 'noise', *FAMILIES)


class ProgressCurriculum:
    """Three independent continuous axes plus layout family conditional on count bin."""

    def __init__(self, anchors, bins, window, mix, warmup, structured, mode, seed):
        if bins < 1 or window < 2 or not all(0 <= x <= 1 for x in (mix, warmup, structured)):
            raise ValueError("Invalid curriculum bins, window or fractions")
        self.anchors, self.bins, self.mode = anchors, bins, mode
        self.mix, self.warmup, self.structured = mix, warmup, structured
        self.rng = np.random.default_rng(seed)
        # Rows 0..2 are count, radius and noise. Rows 3..6 track family by count.
        self.history = [[deque(maxlen=window) for _ in range(bins)] for _ in range(len(AXES))]
        self.steps = np.zeros((len(AXES), bins), dtype=int)
        self.episodes = np.zeros_like(self.steps)
        self.scores = np.zeros_like(self.steps, dtype=float)
        self.previous = np.full_like(self.scores, np.nan)
        self.gap = np.zeros_like(self.scores)
        self.probe_steps = 0
        self.update(0.)

    def update(self, fraction):
        self.epsilon = 1. if self.mode == 'uniform' or fraction < self.warmup else self.mix
        if fraction >= .75:
            self.epsilon = max(.6, self.epsilon)
        if self.mode == 'learnability':
            change = np.zeros_like(self.scores)
            for row, histories in enumerate(self.history):
                for col, history in enumerate(histories):
                    if len(history) >= min(20, history.maxlen):
                        values = np.asarray(history)
                        half = len(values)//2
                        # Shrink early differences while the history fills.
                        change[row,col] = (values[-half:].sum() - values[:half].sum()) / (half+10)
            self.score(change, self.gap)
        self.probs = np.stack([self.distribution(row, np.ones(self.bins)) for row in self.scores[:3]])

    def score(self, change, gap):
        # Scale each component within an axis or within eligible families per count.
        def normalize(values):
            scale = np.maximum(.1, values[:3].max(axis=1, keepdims=True))
            family_scale = np.maximum(.1, values[3:].max(axis=0, keepdims=True))
            return np.vstack((values[:3]/scale, values[3:]/family_scale))
        self.scores = (.5*normalize(np.maximum(change, 0))
                       + .2*normalize(np.maximum(-change, 0))
                       + .3*normalize(np.clip(gap, 0, .2)))

    def distribution(self, score, base):
        base = base / base.sum()
        weights = (score + .02)*base
        return self.epsilon*base + (1-self.epsilon)*weights/weights.sum()

    def sample(self):
        indices = tuple(int(self.rng.choice(self.bins, p=p)) for p in self.probs)
        levels = (np.array(indices) + self.rng.random(3))/self.bins
        count, radius, noise = [interpolate_category(x, self.anchors) for x in levels]
        return Category('continuous', count.num_obstacles, radius.radius_range, noise.noise_std), indices

    def family(self, label, count, rng):
        # Preserve the configured support, including the minimum trap size.
        s = self.structured
        base = np.array([1-s, s/3, s/3, s/3] if count >= 5 else [1-s, s/2, s/2, 0.])
        return rng.choice(FAMILIES, p=self.distribution(self.scores[3:,label[0]], base))

    @staticmethod
    def cells(label, family):
        return (*enumerate(label), (3+FAMILIES.index(family), label[0]))

    def record(self, episode):
        for cell in self.cells(episode['label'], episode['family']):
            self.history[cell[0]][cell[1]].append(episode['safe_success'])
            self.episodes[cell] += 1
            self.steps[cell] += episode.get('steps', 0)

    def log(self, env):
        data = {'probe_steps': self.probe_steps, 'uniform_mix': self.epsilon}
        for row, name in enumerate(AXES):
            for i, history in enumerate(self.history[row]):
                key = f'{name}_bin{i}'
                data['episodes_'+key] = self.episodes[row,i]
                data['steps_'+key] = self.steps[row,i]
                if row < 3:
                    data['sampling_prob_'+key] = self.probs[row,i]
                    data['probe_gap_'+key] = self.gap[row,i]
                if row == 0:
                    data[f'estimated_success_bin{i}'] = (sum(history)+1)/(len(history)+2)
        # Add partial trajectories without counting them again on the next log.
        for label, family, steps in zip(env.episode_labels, env.families, env.step_counts):
            for row, col in self.cells(label, family):
                data[f'steps_{AXES[row]}_bin{col}'] += int(steps)
        return data

    def observe_probes(self, labels, families, on, off):
        counts = np.zeros_like(self.steps)
        raw = np.zeros_like(self.scores)
        assisted = np.zeros_like(self.scores)
        for label, family, a, b in zip(labels, families, on, off):
            for cell in self.cells(label, family):
                counts[cell] += 1
                raw[cell] += b
                assisted[cell] += a
        raw /= counts.clip(min=1)
        assisted /= counts.clip(min=1)
        change = np.where(np.isnan(self.previous), 0., raw-self.previous)
        self.previous = np.where(np.isnan(self.previous), raw, .5*(raw+self.previous))
        self.gap = np.clip(assisted-raw, 0, .2)
        self.score(change, self.gap)


def paired_probes(sampler, config, agent, per_bin, seed):
    """Fixed training-only layouts. Same policy, initial states and noise in both arms."""
    from copy import deepcopy
    from src.vector_env import VectorizedCBFNavEnv
    n = per_bin * sampler.bins
    pool = ProgressCurriculum(sampler.anchors, sampler.bins, 2, 1, 0, sampler.structured, 'uniform', seed)
    # Latin hypercube over the three independent axes.
    indices = np.stack([pool.rng.permutation(n) % sampler.bins for _ in range(3)], axis=1)
    def sample(i):
        pool.probs = np.eye(sampler.bins)[indices[i]]
        return pool.sample()
    bank = VectorizedCBFNavEnv(config, num_envs=n, categories=[pool.anchors.hardest],
                               category_sampler=sample, seed=seed, family_sampler=pool.family,
                               structured_fraction=pool.structured)
    def evaluate(enabled):
        env = deepcopy(bank)
        env.apply_filter = enabled
        outcomes = np.full(n, np.nan)
        for step in range(config.max_episode_steps):
            # Automatic resets consume variable amounts of randomness.
            env.random_generator = np.random.default_rng(seed+step+1)
            actions, _, _ = agent.select_actions(env.observations, deterministic=True)
            *_, info = env.step(actions)
            sampler.probe_steps += n
            for episode in info['finished_episodes']:
                i = episode['env_index']
                if np.isnan(outcomes[i]):
                    outcomes[i] = episode['safe_success']
            if np.isfinite(outcomes).all():
                return outcomes
        raise RuntimeError("Unfinished curriculum probes")
    sampler.observe_probes(bank.episode_labels, bank.families, evaluate(True), evaluate(False))
