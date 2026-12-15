"""Configuration: environment parameters and environment categories.

This module only holds plain data (dataclasses and lists); it has no logic, so every
other module can import it without circular dependencies.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    """One environment category e_i that the curriculum can sample from.

    Attributes:
        name: Human-readable identifier, used in logs and CSV column names.
        num_obstacles: Number of spherical obstacles generated per episode.
        radius_range: (min_radius, max_radius) obstacle radius sampled uniformly.
        noise_std: Standard deviation of the additive velocity disturbance
            (dynamics uncertainty). 0.0 means perfectly known dynamics.
    """
    name: str
    num_obstacles: int
    radius_range: tuple
    noise_std: float


# Ordered roughly easy -> hard (the 'fixed' curriculum relies on this order).
TRAIN_CATEGORIES = [
    Category("sparse",      2, (0.4, 0.8), 0.00),
    Category("medium",      5, (0.4, 0.9), 0.00),
    Category("dense",       9, (0.4, 1.0), 0.00),
    Category("narrow",      7, (0.8, 1.4), 0.10),
    Category("dense_noisy", 9, (0.4, 1.0), 0.30),
]

# Never sampled during training; used only to measure generalization.
HELD_OUT_CATEGORIES = [
    Category("heldout_dense",  12, (0.5, 1.2), 0.20),
    Category("heldout_narrow", 10, (1.0, 1.6), 0.20),
    Category("heldout_big",     8, (1.4, 2.0), 0.10),
]

# Index i < len(TRAIN_CATEGORIES) is a training category; larger indices are held-out.
ALL_CATEGORIES = TRAIN_CATEGORIES + HELD_OUT_CATEGORIES


@dataclass
class EnvConfig:
    """All hyper-parameters of the navigation environment.

    World and dynamics:
        space_dim: 2 (discs) or 3 (spheres).
        world_size: The world is the cube [-world_size/2, world_size/2]^space_dim.
        time_step: Integration step of the single-integrator dynamics x_dot = u.
        max_speed: Maximum control norm ||u||.
        max_episode_steps: Time limit before the episode is truncated.
        goal_radius: Distance to the goal below which the goal counts as reached.
        num_observed_obstacles: How many nearest obstacles appear in the observation.

    Control barrier function  h_i(x) = ||x - center_i|| - radius_i - min_safety_distance:
        min_safety_distance: Minimum physical safety margin (d_min in the proposal).
        cbf_alpha: Class-K gain alpha in  Lgh * u + alpha * h >= 0.
        apply_filter: True -> execute the filtered (safe) action (training);
            False -> execute the raw policy action (unfiltered evaluation).

    Rewards (Eqs. 4-5):
        progress_reward_weight: Multiplier of the per-step progress toward the goal. With
            max_speed * time_step = 0.1 the raw progress is at most 0.1 per step, which the CBF
            reward (up to cbf_reward_weight per step) would drown out; 10 makes the two terms
            comparable. Lower it or raise cbf_reward_weight to trade task speed for safety.
        goal_bonus: Reward for reaching the goal.
        collision_penalty: Penalty for hitting an obstacle.
        cbf_reward_weight: lambda_CBF, weight of the CBF reward term.
        intervention_sigma: sigma, sensitivity of the filter-intervention penalty.

    Observation:
        observe_slot_mask: If True every obstacle slot carries a 0/1 "present" flag. Together with
            the masked normalizer in src/normalization.py this keeps padded (empty) slots out of the
            running statistics, so a policy trained on sparse layouts does not see 1e4-sized
            normalized values when a slot is filled at test time.

    Anti-stall (the CBF filter can freeze the robot in front of an obstacle):
        stall_speed_fraction: Executed speed below this fraction of max_speed counts as stalled.
        stall_penalty: Reward subtracted on every stalled step (0 disables it).
        stall_patience: Consecutive stalled steps before the nominal escape kicks in; it then stays
            on until the filter stops acting.
        nominal_escape: If True and the filter is executed and active while stalled, a tangential
            "slide around the obstacle" velocity is added to the raw control and the result is
            filtered again. This is part of the safety filter, so it is also active in
            filter-on evaluation, never in filter-off evaluation.
        escape_speed_fraction: Magnitude of the escape velocity as a fraction of max_speed.
        timeout_penalty: Reward subtracted when the time limit is hit (CBF-RL paper Table II uses
            10; default 0 because the time limit is not observed and the trainer bootstraps it).

    Adaptive safety preference (Eqs. 12-14):
        adaptive_safety: If True the policy outputs one extra value, the preferred margin.
        max_preferred_margin: Upper bound of the preferred extra clearance.
        preference_reward_weight: Weight rewarding larger preferred margins (beta, Eq. 14).
        preference_penalty_weight: lambda_m, penalty for violating the preferred clearance.
    """
    space_dim: int = 2
    world_size: float = 10.0
    time_step: float = 0.1
    max_speed: float = 1.0
    max_episode_steps: int = 300
    goal_radius: float = 0.4
    num_observed_obstacles: int = 5

    min_safety_distance: float = 0.3
    cbf_alpha: float = 1.0
    apply_filter: bool = True

    progress_reward_weight: float = 10.0
    goal_bonus: float = 10.0
    collision_penalty: float = 10.0
    cbf_reward_weight: float = 0.5
    intervention_sigma: float = 0.5

    observe_slot_mask: bool = True

    stall_speed_fraction: float = 0.1
    stall_penalty: float = 0.05
    stall_patience: int = 10
    nominal_escape: bool = True
    escape_speed_fraction: float = 0.5
    timeout_penalty: float = 0.0

    adaptive_safety: bool = False
    max_preferred_margin: float = 1.0
    preference_reward_weight: float = 0.1
    preference_penalty_weight: float = 1.0


# Values of the fields added after the first experiments. Checkpoints saved before these fields
# existed did not have the behaviour, so they are rebuilt with it switched off.
LEGACY_ENV_DEFAULTS = {
    "observe_slot_mask": False,
    "stall_penalty": 0.0,
    "nominal_escape": False,
    "timeout_penalty": 0.0,
}


def env_config_from_checkpoint(stored_config):
    """Rebuild the EnvConfig saved in a checkpoint, also for checkpoints from older code.

    Args:
        stored_config: dict saved by train.py (dataclasses.asdict(EnvConfig)) or None.

    Returns:
        EnvConfig. Fields missing from the stored dict get LEGACY_ENV_DEFAULTS (the behaviour the
        old checkpoint was trained with), unknown keys are ignored.
    """
    stored_config = dict(stored_config or {})
    known_fields = set(EnvConfig.__dataclass_fields__)
    for field_name, legacy_value in LEGACY_ENV_DEFAULTS.items():
        stored_config.setdefault(field_name, legacy_value)
    return EnvConfig(**{key: value for key, value in stored_config.items() if key in known_fields})
