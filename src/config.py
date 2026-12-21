"""Configuration: PPO hyperparameters, environment parameters, and categories.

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
    skill_tier: int = -1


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
class PPOConfig:
    """PPO hyper-parameters.

    Attributes:
        learning_rate: Adam step size.
        discount_gamma: Reward discount factor.
        gae_lambda: Bias/variance trade-off of generalized advantage estimation.
        clip_range: PPO ratio clipping epsilon.
        update_epochs: Passes over each rollout per update.
        minibatch_size: Samples per gradient step.
        value_loss_coef: Weight of the value-function loss.
        entropy_coef: Weight of the entropy bonus.
        max_grad_norm: Gradient-norm clipping threshold.
        hidden_size: Units per hidden layer of the policy and value networks.
        target_kl: Stop the remaining epochs of an update once the mean approximate KL of an epoch
            exceeds 1.5 * target_kl (guards against rare destabilizing updates). None disables it.
        filter_imitation_coef: Weight of the optional auxiliary loss that pulls the policy mean
            toward the action the safety filter actually executed (direct corrective supervision,
            as described in the CBF-RL paper). 0.0 disables it.
    """
    learning_rate: float = 3e-4
    discount_gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    update_epochs: int = 10
    minibatch_size: int = 256
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.005
    max_grad_norm: float = 0.5
    hidden_size: int = 32
    target_kl: float = 0.03
    filter_imitation_coef: float = 0.5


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

    Adaptive safety preference (Eqs. 12-14):
        adaptive_safety: If True the policy outputs one extra value, the preferred margin.
        max_preferred_margin: Upper bound of the preferred extra clearance.
        preference_reward_weight: Weight rewarding larger preferred margins (beta, Eq. 14).
        preference_penalty_weight: lambda_m, penalty for violating the preferred clearance.

    Paper-matching options (defaults keep the original project behaviour; see paper_matched_env_config):
        step_reward: Reward added every step (project: -0.01 living cost; paper Table II: +0.01 'alive').
        timeout_penalty: Reward penalty (subtracted) when the time limit ends the episode (paper: 10; project: 0).
        wall_barriers: If True the four world walls are CBF constraints h = distance_to_wall - min_safety_distance
            and touching a wall counts as a collision (paper: walls are part of h and rwall = -1).
        randomize_start_goal: If True start and goal are both uniform in the world (paper); if False the start
            is on the left face and the goal on the right face (original project layout).
        min_start_goal_distance: Minimum start-goal distance when randomize_start_goal is True.
        reward_scale: Positive factor applied to the TOTAL reward returned by step(). Does not change which
            policy is optimal (the entropy bonus aside) but keeps returns near O(1-10) so the PPO critic is well
            conditioned when the paper's large weights (100, 20, ...) are used. info["task_reward"] and
            info["cbf_reward"] stay unscaled.

    Difficulty scaling:
        obstacle_count_scale: Multiplier of every category's obstacle count. The category counts are
            defined for 2D; the 3D world holds 10x the volume for the same side length, so with scale 1
            the 3D task is much easier than the 2D task (plain RL: 0.74 vs 0.49 safe success).

    Anti-stall term (fixes the 'safe but stuck' timeouts of the CBF filter):
        stall_penalty_weight: Per-step penalty weight when the executed speed is below
            stall_speed_fraction * max_speed. 0.0 disables the term.
        stall_speed_fraction: Speed (as a fraction of max_speed) below which the robot counts as stalled.
    """
    policy_memory: bool = False
    space_dim: int = 2
    world_size: float = 10.0
    time_step: float = 0.1
    max_speed: float = 1.0
    max_episode_steps: int = 1000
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

    adaptive_safety: bool = False
    max_preferred_margin: float = 1.0
    preference_reward_weight: float = 0.1
    preference_penalty_weight: float = 1.0

    stall_penalty_weight: float = 0.02
    stall_speed_fraction: float = 0.3

    obstacle_count_scale: float = 1.0

    step_reward: float = -0.01
    timeout_penalty: float = 0.0
    wall_barriers: bool = False
    randomize_start_goal: bool = False
    min_start_goal_distance: float = 4.0
    reward_scale: float = 1.0
    certify_eval_routes: bool = False

    def obstacle_count(self, category):
        """Number of obstacles generated for a category after applying obstacle_count_scale.

        Args:
            category: Category. The environment category.

        Returns:
            int. round(category.num_obstacles * obstacle_count_scale), at least 1.
        """
        return max(1, int(round(category.num_obstacles * self.obstacle_count_scale)))


def paper_matched_env_config(**overrides):
    """EnvConfig whose reward balance and world follow CBF-RL (arXiv 2510.14959v6, Table II).

    Paper terms (single-integrator navigation):  r_progress = 20 * (d_prev - d_now) / (v_max * dt),  r_goal = +1,
    r_obstacle = r_wall = -1, r_alive = +0.01, r_timeout = -10 and r_cbf weighted by 100. Mapped onto EnvConfig:
        progress_reward_weight = 20 / (max_speed * time_step)   (progress reward is weight * (d_prev - d_now))
        goal_bonus = 1, collision_penalty = 1, step_reward = +0.01, timeout_penalty = 10, cbf_reward_weight = 100,
        intervention_sigma = 0.5, wall_barriers = True, randomize_start_goal = True, stall penalty off,
        reward_scale = 0.05 (full-speed progress then gives +1 per step instead of +20).

    Args:
        **overrides: any EnvConfig field, applied after the preset (for example space_dim=3,
            apply_filter=False, adaptive_safety=True, obstacle_count_scale=3.0).

    Returns:
        EnvConfig with the paper-matched values and the overrides.
    """
    base_config = EnvConfig()
    paper_values = dict(
        progress_reward_weight=20.0 / (base_config.max_speed * base_config.time_step),
        goal_bonus=1.0, collision_penalty=1.0, step_reward=0.01, timeout_penalty=10.0,
        cbf_reward_weight=100.0, intervention_sigma=0.5, stall_penalty_weight=0.0,
        wall_barriers=True, randomize_start_goal=True, reward_scale=0.05)
    paper_values.update(overrides)
    return EnvConfig(**paper_values)
