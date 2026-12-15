"""Running observation normalization with a standard-deviation floor and masked obstacle slots.

Why this exists (the bug it fixes): the observation pads empty obstacle slots with constants. A
policy trained only on `sparse` (2 obstacles, 5 slots) sees slots 3-5 as constants, so their running
variance is ~0. The old normalizer divided by sqrt(var + 1e-8), so the first time those slots held a
real obstacle (dense, held-out) the normalized value was ~1e4 and got clipped to +-10: the "transfer
failure" partly measured a normalization artifact, not the policy.

Two fixes, both on by default:
  1. std floor: every feature is divided by max(std, std_floor) (default 0.1).
  2. masked slots: if the env exposes a layout with a per-slot "present" flag
     (env.observation_layout, EnvConfig.observe_slot_mask), obstacle features are normalized with
     statistics SHARED across slots and computed only from present slots. Padded slots are set to 0
     after normalization (= "average obstacle", with present=0 telling the network it is empty),
     and the present flag itself is passed through unnormalized.

Pure numpy, so it can be tested without torch.
"""
import numpy as np


class RunningMeanStd:
    """Running mean / variance of a feature vector, merged batch by batch (parallel formula)."""

    def __init__(self, size, epsilon=1e-4):
        """Args:
            size: int. Number of features.
            epsilon: float. Initial pseudo-count (mean 0, variance 1 until data arrives).
        """
        self.mean = np.zeros(size)
        self.variance = np.ones(size)
        self.count = epsilon

    def update(self, batch):
        """Args:
            batch: np.ndarray, shape (batch_size, size). Rows to merge (may be empty).

        Returns:
            None.
        """
        if batch.shape[0] == 0:
            return
        batch_mean = batch.mean(0)
        batch_variance = batch.var(0)
        batch_count = batch.shape[0]
        mean_difference = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean = self.mean + mean_difference * batch_count / total_count
        self.variance = (self.variance * self.count + batch_variance * batch_count
                         + mean_difference ** 2 * self.count * batch_count / total_count) / total_count
        self.count = total_count

    def state(self):
        """Returns:
            tuple (mean, variance, count) for checkpointing.
        """
        return (self.mean.copy(), self.variance.copy(), float(self.count))

    def load(self, state):
        """Args:
            state: tuple (mean, variance, count) from state().

        Returns:
            None.
        """
        self.mean, self.variance, self.count = np.asarray(state[0]), np.asarray(state[1]), float(state[2])


class ObservationNormalizer:
    """Standardizes observations; optionally shares statistics across masked obstacle slots."""

    def __init__(self, observation_dim, layout=None, std_floor=0.1, clip=10.0):
        """Args:
            observation_dim: int. Length of the observation vector.
            layout: dict or None. env.observation_layout with goal_dims, num_slots, slot_size and
                has_mask. Without a layout, or with has_mask False, every feature gets its own
                statistics (still with the std floor).
            std_floor: float. Lower bound of the standard deviation used for dividing.
            clip: float. Normalized values are clipped to [-clip, clip].
        """
        self.observation_dim = observation_dim
        self.layout = dict(layout) if layout else None
        self.std_floor = float(std_floor)
        self.clip = float(clip)
        self.masked = bool(self.layout and self.layout.get("has_mask"))
        if self.masked:
            goal_dims, num_slots, slot_size = (self.layout["goal_dims"], self.layout["num_slots"],
                                               self.layout["slot_size"])
            assert goal_dims + num_slots * slot_size == observation_dim, "layout does not match observation"
            self.goal_stats = RunningMeanStd(goal_dims)
            self.slot_stats = RunningMeanStd(slot_size - 1)   # all slot features except the flag
        else:
            self.full_stats = RunningMeanStd(observation_dim)

    # ---------------------------------------------------------------- helpers
    def _split(self, observations):
        """Args:
            observations: np.ndarray, shape (batch, observation_dim).

        Returns:
            goal: (batch, goal_dims); slot_features: (batch, num_slots, slot_size - 1);
            present: (batch, num_slots) boolean.
        """
        goal_dims, num_slots, slot_size = (self.layout["goal_dims"], self.layout["num_slots"],
                                           self.layout["slot_size"])
        goal = observations[:, :goal_dims]
        slots = observations[:, goal_dims:].reshape(-1, num_slots, slot_size)
        return goal, slots[:, :, :-1], slots[:, :, -1] > 0.5

    def _scale(self, stats):
        """Args:
            stats: RunningMeanStd.

        Returns:
            np.ndarray. Divisor max(std, std_floor) per feature.
        """
        return np.maximum(np.sqrt(stats.variance + 1e-8), self.std_floor)

    # ---------------------------------------------------------------- API
    def update(self, observations):
        """Merge a batch of raw observations into the statistics.

        Args:
            observations: np.ndarray, shape (batch, observation_dim).

        Returns:
            None.
        """
        observations = np.asarray(observations, dtype=np.float64).reshape(-1, self.observation_dim)
        if not self.masked:
            self.full_stats.update(observations)
            return
        goal, slot_features, present = self._split(observations)
        self.goal_stats.update(goal)
        self.slot_stats.update(slot_features[present])   # only real obstacles enter the statistics

    def __call__(self, observation):
        """Normalize one observation or a batch.

        Args:
            observation: np.ndarray, shape (observation_dim,) or (batch, observation_dim).

        Returns:
            np.ndarray with the input's shape.
        """
        observation = np.asarray(observation, dtype=np.float64)
        single = observation.ndim == 1
        batch = observation.reshape(-1, self.observation_dim)
        if not self.masked:
            normalized = (batch - self.full_stats.mean) / self._scale(self.full_stats)
            normalized = np.clip(normalized, -self.clip, self.clip)
        else:
            goal, slot_features, present = self._split(batch)
            goal = np.clip((goal - self.goal_stats.mean) / self._scale(self.goal_stats), -self.clip, self.clip)
            slot_features = np.clip((slot_features - self.slot_stats.mean) / self._scale(self.slot_stats),
                                    -self.clip, self.clip)
            slot_features = slot_features * present[:, :, None]          # padded slots -> 0
            slots = np.concatenate([slot_features, present[:, :, None].astype(np.float64)], axis=2)
            normalized = np.concatenate([goal, slots.reshape(batch.shape[0], -1)], axis=1)
        return normalized[0] if single else normalized

    def state_dict(self):
        """Returns:
            dict with everything needed to rebuild this normalizer (stored in model.pt).
        """
        state = {"observation_dim": self.observation_dim, "layout": self.layout,
                 "std_floor": self.std_floor, "clip": self.clip}
        if self.masked:
            state["goal_stats"] = self.goal_stats.state()
            state["slot_stats"] = self.slot_stats.state()
        else:
            state["full_stats"] = self.full_stats.state()
        return state

    @classmethod
    def from_state_dict(cls, state):
        """Args:
            state: dict from state_dict(), or the legacy tuple (mean, variance, count) of old
                checkpoints (rebuilt per-feature with std_floor 0, i.e. the old behaviour).

        Returns:
            ObservationNormalizer.
        """
        if isinstance(state, (tuple, list)):
            mean = np.asarray(state[0])
            normalizer = cls(mean.shape[0], layout=None, std_floor=0.0)
            normalizer.full_stats.load(state)
            return normalizer
        normalizer = cls(state["observation_dim"], layout=state["layout"],
                         std_floor=state["std_floor"], clip=state["clip"])
        if normalizer.masked:
            normalizer.goal_stats.load(state["goal_stats"])
            normalizer.slot_stats.load(state["slot_stats"])
        else:
            normalizer.full_stats.load(state["full_stats"])
        return normalizer
