"""Tests of the batch acting and parallel-update additions of PPOAgent (run: python -m unittest discover tests)."""
import unittest

import numpy as np
import torch

from src.agent import PPOAgent, RolloutBuffer
from src.config import PPOConfig


def make_rollout(horizon, num_envs, observation_dim=6, action_dim=2, seed=0):
    """Synthetic rollout arrays for the agent tests.

    Args:
        horizon: int. Steps per environment.
        num_envs: int. Number of parallel environments.
        observation_dim: int. Observation size.
        action_dim: int. Action size.
        seed: int. Random seed.

    Returns:
        dict of np.ndarrays with keys observations (T,N,D), actions (T,N,A), log_probs (T,N), rewards (T,N),
        dones (T,N), values (T,N), executed_actions (T,N,A), last_values (N,).
    """
    random_generator = np.random.default_rng(seed)
    return {"observations": random_generator.normal(size=(horizon, num_envs, observation_dim)),
            "actions": random_generator.normal(size=(horizon, num_envs, action_dim)),
            "log_probs": -random_generator.uniform(0.5, 2.0, size=(horizon, num_envs)),
            "rewards": random_generator.normal(size=(horizon, num_envs)),
            "dones": (random_generator.random((horizon, num_envs)) < 0.1).astype(float),
            "values": random_generator.normal(size=(horizon, num_envs)),
            "executed_actions": np.clip(random_generator.normal(size=(horizon, num_envs, action_dim)), -1, 1),
            "last_values": random_generator.normal(size=num_envs)}


class ParallelAgentTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_policy_acts_and_updates_on_cuda(self):
        agent = PPOAgent(6, 2, PPOConfig(update_epochs=1, minibatch_size=4), device="cuda")
        buffer = RolloutBuffer()
        for observation in np.random.default_rng(0).normal(size=(4, 6)):
            action, log_prob, value = agent.select_action(observation)
            buffer.add(observation, action, log_prob, 1.0, False, value)

        stats = agent.update(buffer, last_value=0.0)

        self.assertEqual(next(agent.actor_critic.parameters()).device.type, "cuda")
        self.assertTrue(np.isfinite(stats["policy_loss"]))

    def test_single_env_parallel_update_equals_sequential_update(self):
        rollout = make_rollout(horizon=64, num_envs=1)
        sequential_agent = PPOAgent(6, 2)
        parallel_agent = PPOAgent(6, 2)
        parallel_agent.actor_critic.load_state_dict(sequential_agent.actor_critic.state_dict())
        buffer = RolloutBuffer()
        for step in range(64):
            buffer.add(rollout["observations"][step, 0], rollout["actions"][step, 0], rollout["log_probs"][step, 0],
                       rollout["rewards"][step, 0], bool(rollout["dones"][step, 0]), rollout["values"][step, 0],
                       executed_action=rollout["executed_actions"][step, 0])
        torch.manual_seed(5)
        sequential_stats = sequential_agent.update(buffer, float(rollout["last_values"][0]))
        torch.manual_seed(5)
        parallel_stats = parallel_agent.update_parallel(**rollout)
        for name in sequential_stats:
            self.assertAlmostEqual(sequential_stats[name], parallel_stats[name], places=6, msg=name)

    def test_gae_is_computed_per_environment(self):
        """Advantages of env j must not depend on the other envs: compare with an independent numpy GAE."""
        rollout = make_rollout(horizon=20, num_envs=3, seed=2)
        agent = PPOAgent(6, 2)
        captured = {}
        agent._optimize_policy = lambda observations, actions, executed, log_probs, advantages, returns: \
            captured.update(advantages=advantages, returns=returns) or {}
        agent.update_parallel(**rollout)
        gamma, lam = agent.config.discount_gamma, agent.config.gae_lambda
        expected = np.zeros((20, 3))
        for env_index in range(3):
            running = 0.0
            for step in reversed(range(20)):
                not_done = 1.0 - rollout["dones"][step, env_index]
                next_value = (rollout["last_values"][env_index] if step == 19
                              else rollout["values"][step + 1, env_index])
                delta = rollout["rewards"][step, env_index] + gamma * next_value * not_done - rollout["values"][step, env_index]
                running = delta + gamma * lam * not_done * running
                expected[step, env_index] = running
        np.testing.assert_allclose(captured["advantages"], expected.reshape(-1))

    def test_batch_acting_shapes(self):
        agent = PPOAgent(6, 2)
        actions, log_probs, values = agent.select_actions(np.zeros((5, 6)))
        self.assertEqual((actions.shape, log_probs.shape, values.shape), ((5, 2), (5,), (5,)))
        self.assertEqual(agent.estimate_values(np.zeros((5, 6))).shape, (5,))


if __name__ == "__main__":
    unittest.main()
