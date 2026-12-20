"""Compact PPO agent: diagonal Gaussian policy, GAE advantages, running observation normalisation."""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from src.config import PPOConfig


class RunningNormalizer:
    """Tracks a running mean / variance of observations and standardizes new ones."""

    def __init__(self, observation_dim, epsilon=1e-4, minimum_std=0.1):
        """Args:
            observation_dim: int. Size of the observation vector.
            epsilon: float. Initial pseudo-count that avoids division by zero.
            minimum_std: float. Floor of the standard deviation used for scaling. Without it a
                feature that was constant during training (for example the padded obstacle slots
                of a policy trained on 2 obstacles, variance ~1e-10) would be amplified ~10,000x as
                soon as it varies, saturating the network input at +-10.
        """
        self.mean = np.zeros(observation_dim)
        self.variance = np.ones(observation_dim)
        self.count = epsilon
        self.minimum_std = minimum_std

    def update(self, observation_batch):
        """Merge a batch of observations into the running statistics (parallel-variance formula).

        Args:
            observation_batch: np.ndarray, shape (batch_size, observation_dim).

        Returns:
            None. Updates self.mean, self.variance and self.count in place.
        """
        batch_mean = observation_batch.mean(0)
        batch_variance = observation_batch.var(0)
        batch_count = observation_batch.shape[0]
        mean_difference = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean = self.mean + mean_difference * batch_count / total_count
        self.variance = (self.variance * self.count + batch_variance * batch_count
                         + mean_difference ** 2 * self.count * batch_count / total_count) / total_count
        self.count = total_count

    def __call__(self, observation):
        """Standardize observation(s) with the current statistics and clip to [-10, 10].

        Args:
            observation: np.ndarray, shape (observation_dim,) or (batch_size, observation_dim).

        Returns:
            np.ndarray with the same shape as the input.
        """
        standard_deviation = np.maximum(np.sqrt(self.variance + 1e-8), self.minimum_std)
        standardized = (observation - self.mean) / standard_deviation
        return np.clip(standardized, -10.0, 10.0)


def build_mlp(input_size, output_size, hidden_size):
    """Two-hidden-layer ReLU MLP.

    Args:
        input_size: int. Number of input features.
        output_size: int. Number of output units.
        hidden_size: int. Units in each hidden layer.

    Returns:
        nn.Sequential mapping (batch, input_size) -> (batch, output_size).
    """
    return nn.Sequential(
        nn.Linear(input_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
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
        self.executed_actions = []

    def add(self, observation, action, log_prob, reward, done, value, executed_action=None):
        """Append one transition.

        Args:
            observation: np.ndarray. Raw (un-normalized) observation the action was taken from.
            action: np.ndarray. Unclipped sampled action.
            log_prob: float. Log-probability of the action under the behaviour policy.
            reward: float. Reward received.
            done: bool. True if the episode ended (terminated or truncated) after this step.
            value: float. Critic estimate V(observation).
            executed_action: np.ndarray or None. Action actually executed after safety filtering
                (policy units); defaults to the sampled action (clipped to [-1, 1]).

        Returns:
            None.
        """
        self.executed_actions.append(np.clip(action, -1.0, 1.0) if executed_action is None
                                     else executed_action)
        self.observations.append(observation)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(float(done))
        self.values.append(value)


class PPOAgent:
    """PPO agent: acting, value estimation, update, and checkpointing."""

    def __init__(self, observation_dim, action_dim, config: PPOConfig = None, device="cpu"):
        """Args:
            observation_dim: int. Size of the observation vector.
            action_dim: int. Size of the action vector.
            config: PPOConfig or None (defaults).
            device: str or torch.device. Device for policy inference and PPO optimization.
        """
        self.config = config or PPOConfig()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but it is not available in this PyTorch environment.")
        self.actor_critic = ActorCritic(observation_dim, action_dim, self.config.hidden_size)
        self.actor_critic.to(self.device)
        self.policy_parameters = (list(self.actor_critic.policy_net.parameters())
                                  + [self.actor_critic.log_std])
        self.value_parameters = list(self.actor_critic.value_net.parameters())
        self.optimizer = torch.optim.Adam(self.actor_critic.parameters(),
                                          lr=self.config.learning_rate)
        self.observation_normalizer = RunningNormalizer(observation_dim)
        # 1 = feed this observation entry to the networks, 0 = hide it (see set_observation_mask).
        self.observation_mask = np.ones(observation_dim)

    def set_observation_mask(self, mask):
        """Hide observation entries the policy never saw varying during training.

        A policy trained on environments with at most 2 obstacles never sees obstacle slots 3-5
        change, so their first-layer weights stay at their random initialisation. Masking those
        entries (after normalisation) makes evaluation in denser environments well defined: the
        policy simply keeps using the 2 nearest obstacles.

        Args:
            mask: array-like of 0/1, shape (observation_dim,).

        Returns:
            None. Stored in the agent and in saved checkpoints.
        """
        self.observation_mask = np.asarray(mask, dtype=np.float64)

    def set_learning_rate(self, learning_rate):
        """Args:
            learning_rate: float. New Adam step size (used for linear annealing).

        Returns:
            None.
        """
        for parameter_group in self.optimizer.param_groups:
            parameter_group["lr"] = learning_rate

    # ------------------------------------------------------------- acting
    def _to_normalized_tensor(self, observation):
        """Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.

        Returns:
            torch.Tensor (float32), normalized with the current running statistics.
        """
        normalized = self.observation_normalizer(np.asarray(observation, dtype=np.float64))
        return torch.as_tensor(normalized * self.observation_mask, dtype=torch.float32, device=self.device)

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
        log_prob = float(distribution.log_prob(action).sum().item())
        value = float(self.actor_critic.value_net(normalized_observation).item())
        return action.cpu().numpy(), log_prob, value

    @torch.no_grad()
    def estimate_value(self, observation):
        """Args:
            observation: np.ndarray, shape (observation_dim,). Raw observation.

        Returns:
            float. Critic estimate V(observation).
        """
        return float(self.actor_critic.value_net(self._to_normalized_tensor(observation)).item())

    @torch.no_grad()
    def select_actions(self, observations, deterministic=False):
        """Sample one action per row for a batch of observations (parallel environments).

        Args:
            observations: np.ndarray, shape (batch, observation_dim). Raw observations.

        Returns:
            actions: np.ndarray, shape (batch, action_dim). Unclipped sampled actions.
            log_probs: np.ndarray, shape (batch,). Log-probability of each action under the current policy.
            values: np.ndarray, shape (batch,). Critic estimate of every observation.
        """
        normalized_observations = self._to_normalized_tensor(observations)
        distribution = self.actor_critic.action_distribution(normalized_observations)
        actions = distribution.mean if deterministic else distribution.sample()
        log_probs = distribution.log_prob(actions).sum(-1)
        values = self.actor_critic.value_net(normalized_observations).squeeze(-1)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    @torch.no_grad()
    def estimate_values(self, observations):
        """Critic estimates for a batch of observations.

        Args:
            observations: np.ndarray, shape (batch, observation_dim). Raw observations.

        Returns:
            np.ndarray, shape (batch,). V(observation) for every row.
        """
        return (self.actor_critic.value_net(self._to_normalized_tensor(observations))
                .squeeze(-1).cpu().numpy())

    # ------------------------------------------------------------- update
    def update_parallel(self, observations, actions, log_probs, rewards, dones, values, executed_actions,
                        last_values):
        """PPO update from a rollout collected by several parallel environments.

        Advantages are computed per environment (GAE along the time axis) and the (time x env) samples are
        then flattened and optimized with exactly the same epochs / clipping / losses as update().

        Args:
            observations: np.ndarray, shape (horizon, num_envs, observation_dim). Raw observations.
            actions: np.ndarray, shape (horizon, num_envs, action_dim). Sampled (unclipped) actions.
            log_probs: np.ndarray, shape (horizon, num_envs). Log-probability of each sampled action.
            rewards: np.ndarray, shape (horizon, num_envs). Rewards (time-limit bootstrap already added).
            dones: np.ndarray, shape (horizon, num_envs). 1.0 where the episode ended after that step.
            values: np.ndarray, shape (horizon, num_envs). Critic estimates at the time of acting.
            executed_actions: np.ndarray, shape (horizon, num_envs, action_dim). Actions executed after filtering.
            last_values: np.ndarray, shape (num_envs,). Critic estimate of the observation after the last step.

        Returns:
            dict with the same keys as update().
        """
        config = self.config
        horizon, num_envs = rewards.shape
        advantages = np.zeros((horizon, num_envs))
        running_advantage = np.zeros(num_envs)
        for step_index in reversed(range(horizon)):
            not_done = 1.0 - dones[step_index]
            next_values = last_values if step_index == horizon - 1 else values[step_index + 1]
            td_errors = rewards[step_index] + config.discount_gamma * next_values * not_done - values[step_index]
            running_advantage = td_errors + config.discount_gamma * config.gae_lambda * not_done * running_advantage
            advantages[step_index] = running_advantage
        returns = advantages + values
        flat = lambda array: array.reshape(horizon * num_envs, *array.shape[2:])
        return self._optimize_policy(flat(np.asarray(observations, dtype=np.float64)), flat(actions),
                                     flat(executed_actions), flat(log_probs), flat(advantages), flat(returns))

    def update(self, buffer: RolloutBuffer, last_value: float):
        """Run PPO on one rollout: compute GAE advantages, then several clipped-loss epochs.

        Observations are normalized with the statistics that were frozen during the rollout;
        the statistics are refreshed with this rollout only at the end.

        Args:
            buffer: RolloutBuffer holding the rollout (num_steps transitions).
            last_value: float. Critic estimate of the observation after the last step
                (used to bootstrap; ignored if the last step ended an episode).

        Returns:
            dict with the mean over all minibatches and epochs of
                "policy_loss": PPO clipped surrogate loss,
                "value_loss": critic mean squared error against the GAE returns,
                "entropy": policy entropy (sum over action dimensions),
                "approx_kl": mean (old_log_prob - new_log_prob), how far the policy moved,
                "clip_fraction": fraction of samples whose probability ratio was clipped,
                "policy_std": mean standard deviation of the Gaussian policy,
                "epochs_run": number of epochs actually run (fewer than update_epochs when the
                    target_kl early stop triggered).
        """
        config = self.config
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

        return self._optimize_policy(raw_observations, np.asarray(buffer.actions),
                                     np.asarray(buffer.executed_actions), np.asarray(buffer.log_probs),
                                     advantages, returns)

    def _optimize_policy(self, raw_observations, actions, executed_actions, old_log_probs, advantages, returns):
        """Clipped-surrogate PPO epochs on flattened samples (shared by update and update_parallel).

        Observations are normalized with the statistics frozen during the rollout; the statistics are refreshed
        with this rollout only at the end.

        Args:
            raw_observations: np.ndarray, shape (num_samples, observation_dim). Raw observations.
            actions: np.ndarray, shape (num_samples, action_dim). Sampled (unclipped) actions.
            executed_actions: np.ndarray, shape (num_samples, action_dim). Actions executed after filtering.
            old_log_probs: np.ndarray, shape (num_samples,). Log-probabilities under the behaviour policy.
            advantages: np.ndarray, shape (num_samples,). GAE advantages (normalized inside).
            returns: np.ndarray, shape (num_samples,). Value targets (advantages + values).

        Returns:
            dict with policy_loss, value_loss, entropy, approx_kl, clip_fraction, policy_std, epochs_run
            (see update()).
        """
        config = self.config
        num_steps = len(advantages)
        observations = torch.as_tensor(self.observation_normalizer(raw_observations) * self.observation_mask,
                                       dtype=torch.float32, device=self.device)
        executed_actions = torch.as_tensor(np.asarray(executed_actions), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        normalized_advantages = torch.as_tensor(
            (advantages - advantages.mean()) / (advantages.std() + 1e-8),
            dtype=torch.float32, device=self.device)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        loss_history = {"policy_loss": [], "value_loss": [], "entropy": [],
                        "approx_kl": [], "clip_fraction": []}
        epochs_run = 0
        for _epoch in range(config.update_epochs):
            epochs_run += 1
            epoch_kl_values = []
            shuffled_indices = torch.randperm(num_steps, device=self.device)
            for start_index in range(0, num_steps, config.minibatch_size):
                batch_indices = shuffled_indices[start_index:start_index + config.minibatch_size]
                distribution = self.actor_critic.action_distribution(observations[batch_indices])
                new_log_probs = distribution.log_prob(actions[batch_indices]).sum(-1)
                probability_ratio = (new_log_probs - old_log_probs[batch_indices]).exp()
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
                if config.filter_imitation_coef > 0.0:
                    imitation_loss = ((distribution.mean - executed_actions[batch_indices]) ** 2).sum(-1).mean()
                    total_loss = total_loss + config.filter_imitation_coef * imitation_loss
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
                batch_kl = (old_log_probs[batch_indices] - new_log_probs).mean().item()
                epoch_kl_values.append(batch_kl)
                loss_history["approx_kl"].append(batch_kl)
                loss_history["clip_fraction"].append(
                    ((probability_ratio - 1.0).abs() > config.clip_range).float().mean().item())
            if config.target_kl is not None and np.mean(epoch_kl_values) > 1.5 * config.target_kl:
                break  # the policy already moved far enough from the behaviour policy

        self.observation_normalizer.update(raw_observations)
        mean_stats = {name: float(np.mean(values)) for name, values in loss_history.items()}
        mean_stats["policy_std"] = float(self.actor_critic.log_std.exp().mean().item())
        mean_stats["epochs_run"] = float(epochs_run)
        return mean_stats

    # ----------------------------------------------------------- save/load
    def save(self, path, env_config=None, metadata=None):
        """Save network weights, observation statistics and (optionally) the env config.

        Args:
            path: str. Output file path (.pt).
            env_config: dict or None. EnvConfig as a dict, stored so evaluation can rebuild the env.
            metadata: dict or None. Free-form information stored with the model, e.g.
                {"train_categories": [...]} so evaluation knows which categories were trained on.

        Returns:
            None.
        """
        torch.save({"actor_critic": {name: tensor.detach().cpu()
                                     for name, tensor in self.actor_critic.state_dict().items()},
                    "normalizer": (self.observation_normalizer.mean,
                                   self.observation_normalizer.variance,
                                   self.observation_normalizer.count),
                    "observation_mask": self.observation_mask,
                    "env_config": env_config,
                    "metadata": metadata or {}}, path)

    def initialize_from_checkpoint(self, checkpoint_path, normalizer_count_cap=100_000):
        """Warm start: copy the network weights and observation statistics of a trained agent.

        The optimizer state is NOT copied (a fresh Adam is used for the new training stage). The
        normalizer's sample count is capped so that the statistics of the new, different
        environments are absorbed within a few dozen updates instead of being swamped by the
        millions of samples of the previous stage.

        Args:
            checkpoint_path: str. model.pt written by save() with the same observation/action sizes.
            normalizer_count_cap: float. Upper bound of the normalizer's count after loading.

        Returns:
            None. Weights and normalizer are updated in place; the observation mask is left unchanged
            (set it afterwards with set_observation_mask).
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        mean, variance, count = checkpoint["normalizer"]
        self.observation_normalizer.mean = np.asarray(mean).copy()
        self.observation_normalizer.variance = np.asarray(variance).copy()
        self.observation_normalizer.count = min(float(count), float(normalizer_count_cap))

    @classmethod
    def load(cls, path, observation_dim, action_dim, device="cpu"):
        """Load an agent saved with save().

        Args:
            path: str. Checkpoint file path.
            observation_dim: int. Must match the saved network.
            action_dim: int. Must match the saved network.
            device: str or torch.device. Device to load the agent onto.

        Returns:
            agent: PPOAgent with restored weights and normalizer statistics.
            env_config: dict or None. The stored environment configuration.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(observation_dim, action_dim, device=device)
        agent.actor_critic.load_state_dict(checkpoint["actor_critic"])
        (agent.observation_normalizer.mean,
         agent.observation_normalizer.variance,
         agent.observation_normalizer.count) = checkpoint["normalizer"]
        agent.observation_mask = np.asarray(checkpoint.get("observation_mask", np.ones(observation_dim)))
        return agent, checkpoint.get("env_config")
