"""Compact PPO agent: diagonal Gaussian policy, GAE advantages, running observation normalisation."""
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from src.normalization import ObservationNormalizer


@dataclass
class PPOConfig:
    """PPO hyper-parameters.

    Attributes:
        learning_rate: Initial Adam step size.
        anneal_lr: If True the step size decays linearly to 0 over training (train.py passes the
            current value to update()).
        discount_gamma: Reward discount factor.
        gae_lambda: Bias/variance trade-off of generalized advantage estimation.
        clip_range: PPO ratio clipping epsilon.
        update_epochs: Maximum passes over each rollout per update.
        minibatch_size: Samples per gradient step.
        value_loss_coef: Weight of the value-function loss.
        entropy_coef: Weight of the entropy bonus (0.005 keeps the policy std from collapsing
            early; the old default 0.0 let it shrink before the hard categories were explored).
        target_kl: Early stop: the update stops as soon as a minibatch's approximate KL exceeds
            kl_stop_factor * target_kl (None disables it). Before this, one dim3 cbf_fixed update
            reached an approximate KL of 0.18.
        kl_stop_factor: See target_kl.
        max_grad_norm: Gradient-norm clipping threshold.
        hidden_size: Units per hidden layer of the policy and value networks.
        std_floor: Lower bound of the observation standard deviation in the normalizer.
    """
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    discount_gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    update_epochs: int = 10
    minibatch_size: int = 256
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.005
    target_kl: float = 0.02
    kl_stop_factor: float = 1.5
    max_grad_norm: float = 0.5
    hidden_size: int = 128
    std_floor: float = 0.1


def build_mlp(input_size, output_size, hidden_size):
    """Two-hidden-layer tanh MLP.

    Args:
        input_size: int. Number of input features.
        output_size: int. Number of output units.
        hidden_size: int. Units in each hidden layer.

    Returns:
        nn.Sequential mapping (batch, input_size) -> (batch, output_size).
    """
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, output_size))


class ActorCritic(nn.Module):
    """Gaussian policy (state-dependent mean, state-independent std) and a value network."""

    def __init__(self, observation_dim, action_dim, hidden_size):
        """Args:
            observation_dim: int. Size of the (normalized) observation.
            action_dim: int. Size of the action vector.
            hidden_size: int. Units per hidden layer.
        """
        super().__init__()
        self.policy_net = build_mlp(observation_dim, action_dim, hidden_size)
        self.value_net = build_mlp(observation_dim, 1, hidden_size)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def action_distribution(self, normalized_observation):
        """Args:
            normalized_observation: torch.Tensor, shape (batch, observation_dim) or (observation_dim,).

        Returns:
            torch.distributions.Normal over actions (independent per action dimension).
        """
        return Normal(self.policy_net(normalized_observation), self.log_std.exp())


class RolloutBuffer:
    """Stores one rollout of transitions collected with the current policy."""

    def __init__(self):
        """Create empty lists for observations, actions, log_probs, rewards, dones and values."""
        self.observations, self.actions, self.log_probs = [], [], []
        self.rewards, self.dones, self.values = [], [], []

    def add(self, observation, action, log_prob, reward, done, value):
        """Append one transition.

        Args:
            observation: np.ndarray. Raw (un-normalized) observation the action was taken from.
            action: np.ndarray. The action the update trains on: the unclipped sampled action, or
                (train.py --update_action executed) the CBF-filtered action that was executed.
            log_prob: float. Log-probability of that action under the behaviour policy.
            reward: float. Reward received.
            done: bool. True if the episode ended (terminated or truncated) after this step.
            value: float. Critic estimate V(observation).

        Returns:
            None.
        """
        self.observations.append(observation)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(float(done))
        self.values.append(value)


class PPOAgent:
    """PPO agent: acting, value estimation, update, and checkpointing."""

    def __init__(self, observation_dim, action_dim, config: PPOConfig = None, observation_layout=None):
        """Args:
            observation_dim: int. Size of the observation vector.
            action_dim: int. Size of the action vector.
            config: PPOConfig or None (defaults).
            observation_layout: dict or None. env.observation_layout; enables the masked
                obstacle-slot normalization (see src/normalization.py).
        """
        self.config = config or PPOConfig()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.actor_critic = ActorCritic(observation_dim, action_dim, self.config.hidden_size)
        self.policy_parameters = (list(self.actor_critic.policy_net.parameters())
                                  + [self.actor_critic.log_std])
        self.value_parameters = list(self.actor_critic.value_net.parameters())
        self.optimizer = torch.optim.Adam(self.actor_critic.parameters(),
                                          lr=self.config.learning_rate)
        self.observation_normalizer = ObservationNormalizer(observation_dim, layout=observation_layout,
                                                            std_floor=self.config.std_floor)

    # ------------------------------------------------------------- acting
    def _to_normalized_tensor(self, observation):
        """Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.

        Returns:
            torch.Tensor (float32), normalized with the current running statistics.
        """
        normalized = self.observation_normalizer(np.asarray(observation, dtype=np.float64))
        return torch.as_tensor(normalized, dtype=torch.float32)

    @torch.no_grad()
    def select_action(self, observation, deterministic=False):
        """Choose an action for one observation.

        Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.
            deterministic: bool. True -> use the policy mean (evaluation); False -> sample.

        Returns:
            action: np.ndarray, shape (action_dim,). Unclipped (the environment clips it).
            log_prob: float. Log-probability of that action under the current policy.
            value: float. Critic estimate of the observation.
        """
        normalized_observation = self._to_normalized_tensor(observation)
        distribution = self.actor_critic.action_distribution(normalized_observation)
        action = distribution.mean if deterministic else distribution.sample()
        log_prob = float(distribution.log_prob(action).sum())
        value = float(self.actor_critic.value_net(normalized_observation))
        return action.numpy(), log_prob, value

    @torch.no_grad()
    def log_prob_of(self, observation, action):
        """Log-probability of a given action (e.g. the CBF-filtered, executed one) under the policy.

        Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.
            action: np.ndarray, shape (action_dim,). Action in the policy's (unclipped) action space.

        Returns:
            float. Sum over action dimensions of the Gaussian log-density.
        """
        distribution = self.actor_critic.action_distribution(self._to_normalized_tensor(observation))
        return float(distribution.log_prob(torch.as_tensor(action, dtype=torch.float32)).sum())

    @torch.no_grad()
    def estimate_value(self, observation):
        """Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.

        Returns:
            float. Critic estimate V(observation).
        """
        return float(self.actor_critic.value_net(self._to_normalized_tensor(observation)))

    # ------------------------------------------------------------- update
    def update(self, buffer: RolloutBuffer, last_value: float, learning_rate: float = None):
        """Run PPO on one rollout: compute GAE advantages, then several clipped-loss epochs.

        Observations are normalized with the statistics that were frozen during the rollout;
        the statistics are refreshed with this rollout only at the end.

        Args:
            buffer: RolloutBuffer holding the rollout (num_steps transitions).
            last_value: float. Critic estimate of the observation after the last step
                (used to bootstrap; ignored if the last step ended an episode).
            learning_rate: float or None. Step size for this update (LR annealing); None keeps
                the current one.

        Returns:
            dict with the mean over all minibatches and epochs of
                "policy_loss": PPO clipped surrogate loss,
                "value_loss": critic mean squared error against the GAE returns,
                "entropy": policy entropy (sum over action dimensions),
                "approx_kl": mean of (ratio - 1) - log(ratio) (low-variance, non-negative KL
                    estimator), how far the policy moved,
                "clip_fraction": fraction of samples whose probability ratio was clipped,
                "policy_std": mean standard deviation of the Gaussian policy,
                "learning_rate": step size used,
                "epochs_completed": passes over the rollout before the KL early stop (fractional),
                "kl_early_stop": 1.0 if the target-KL early stop fired, else 0.0.
        """
        config = self.config
        if learning_rate is not None:
            for parameter_group in self.optimizer.param_groups:
                parameter_group["lr"] = learning_rate
        raw_observations = np.asarray(buffer.observations, dtype=np.float64)
        rewards = np.asarray(buffer.rewards, dtype=np.float64)
        dones = np.asarray(buffer.dones, dtype=np.float64)
        values = np.asarray(buffer.values, dtype=np.float64)
        num_steps = len(rewards)

        # Generalized advantage estimation, computed backwards through the rollout
        advantages = np.zeros(num_steps)
        running_advantage = 0.0
        for step_index in reversed(range(num_steps)):
            not_done = 1.0 - dones[step_index]
            next_value = last_value if step_index == num_steps - 1 else values[step_index + 1]
            td_error = rewards[step_index] + config.discount_gamma * next_value * not_done - values[step_index]
            running_advantage = td_error + config.discount_gamma * config.gae_lambda * not_done * running_advantage
            advantages[step_index] = running_advantage
        returns = advantages + values

        observations = torch.as_tensor(self.observation_normalizer(raw_observations), dtype=torch.float32)
        actions = torch.as_tensor(np.asarray(buffer.actions), dtype=torch.float32)
        old_log_probs = torch.as_tensor(buffer.log_probs, dtype=torch.float32)
        normalized_advantages = torch.as_tensor(
            (advantages - advantages.mean()) / (advantages.std() + 1e-8), dtype=torch.float32)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32)

        loss_history = {"policy_loss": [], "value_loss": [], "entropy": [],
                        "approx_kl": [], "clip_fraction": []}
        minibatches_per_epoch = int(np.ceil(num_steps / config.minibatch_size))
        minibatches_done = 0
        stopped_early = False
        for _epoch in range(config.update_epochs):
            shuffled_indices = torch.randperm(num_steps)
            for start_index in range(0, num_steps, config.minibatch_size):
                batch_indices = shuffled_indices[start_index:start_index + config.minibatch_size]
                distribution = self.actor_critic.action_distribution(observations[batch_indices])
                new_log_probs = distribution.log_prob(actions[batch_indices]).sum(-1)
                log_ratio = new_log_probs - old_log_probs[batch_indices]
                probability_ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((probability_ratio - 1.0) - log_ratio).mean().item()
                if config.target_kl is not None and approx_kl > config.kl_stop_factor * config.target_kl:
                    stopped_early = True   # skip this step: the policy already moved far enough
                    break
                batch_advantages = normalized_advantages[batch_indices]
                policy_loss = -torch.min(
                    probability_ratio * batch_advantages,
                    probability_ratio.clamp(1 - config.clip_range, 1 + config.clip_range) * batch_advantages
                ).mean()
                predicted_values = self.actor_critic.value_net(observations[batch_indices]).squeeze(-1)
                value_loss = ((predicted_values - returns_tensor[batch_indices]) ** 2).mean()
                entropy = distribution.entropy().sum(-1).mean()
                total_loss = (policy_loss + config.value_loss_coef * value_loss
                              - config.entropy_coef * entropy)
                self.optimizer.zero_grad()
                total_loss.backward()
                # Clip policy and value gradients SEPARATELY: the value loss is much larger than the
                # policy loss, so a joint norm would be dominated by it and shrink the policy update.
                nn.utils.clip_grad_norm_(self.policy_parameters, config.max_grad_norm)
                nn.utils.clip_grad_norm_(self.value_parameters, config.max_grad_norm)
                self.optimizer.step()
                loss_history["policy_loss"].append(policy_loss.item())
                loss_history["value_loss"].append(value_loss.item())
                loss_history["entropy"].append(entropy.item())
                loss_history["approx_kl"].append(approx_kl)
                loss_history["clip_fraction"].append(
                    ((probability_ratio - 1.0).abs() > config.clip_range).float().mean().item())
                minibatches_done += 1
            if stopped_early:
                break

        self.observation_normalizer.update(raw_observations)
        mean_stats = {name: float(np.mean(values)) if values else float("nan")
                      for name, values in loss_history.items()}
        mean_stats["policy_std"] = float(self.actor_critic.log_std.exp().mean().item())
        mean_stats["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        mean_stats["epochs_completed"] = minibatches_done / minibatches_per_epoch
        mean_stats["kl_early_stop"] = float(stopped_early)
        return mean_stats

    # ----------------------------------------------------------- save/load
    def save(self, path, env_config=None, metadata=None):
        """Save network weights, observation statistics, PPO config and (optionally) the env config.

        Args:
            path: str. Output file path (.pt).
            env_config: dict or None. EnvConfig as a dict, stored so evaluation can rebuild the env.
            metadata: dict or None. Free-form information stored with the model, e.g.
                {"train_categories": [...]} so evaluation knows which categories were trained on.

        Returns:
            None.
        """
        torch.save({"actor_critic": self.actor_critic.state_dict(),
                    "normalizer": self.observation_normalizer.state_dict(),
                    "ppo_config": asdict(self.config),
                    "env_config": env_config,
                    "metadata": metadata or {}}, path)

    @classmethod
    def load(cls, path, observation_dim, action_dim):
        """Load an agent saved with save() (also checkpoints from before the normalizer change).

        Args:
            path: str. Checkpoint file path.
            observation_dim: int. Must match the saved network.
            action_dim: int. Must match the saved network.

        Returns:
            agent: PPOAgent with restored weights and normalizer statistics.
            env_config: dict or None. The stored environment configuration.
        """
        checkpoint = torch.load(path, weights_only=False)
        stored_ppo = checkpoint.get("ppo_config") or {}
        known_fields = {field.name for field in fields(PPOConfig)}
        config = PPOConfig(**{key: value for key, value in stored_ppo.items() if key in known_fields})
        agent = cls(observation_dim, action_dim, config)
        agent.actor_critic.load_state_dict(checkpoint["actor_critic"])
        agent.observation_normalizer = ObservationNormalizer.from_state_dict(checkpoint["normalizer"])
        return agent, checkpoint.get("env_config")
