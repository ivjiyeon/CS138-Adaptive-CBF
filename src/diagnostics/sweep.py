"""Evaluate trusted local checkpoints on identical continuous difficulty probes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.agent import PPOAgent
from src.config import EnvConfig
from src.train_parallel import DEFAULT_DIFFICULTY_ANCHORS
from src.curricula.continuous_curriculum import interpolate_category
from src.vector_env import VectorizedCBFNavEnv


class ProbeBatch(VectorizedCBFNavEnv):
    # Keep RNG streams aligned across policies. Only the first episode counts.
    frozen = False

    def reset_envs(self, indices):
        if not self.frozen:
            super().reset_envs(indices)


@torch.no_grad()
def probe(path, episodes, enabled=True):
    config = EnvConfig(**torch.load(path, map_location="cpu", weights_only=False)["env_config"])
    levels = (np.arange(10) + .5) / 10
    categories = [interpolate_category(level, DEFAULT_DIFFICULTY_ANCHORS) for level in levels]
    env = ProbeBatch(config, len(levels)*episodes, categories=categories, seed=789321,
                     category_sampler=lambda index: (categories[index//episodes], index//episodes))
    env.frozen = True
    env.apply_filter = enabled
    agent, _ = PPOAgent.load(path, env.observation_dim, env.action_dim)
    active = np.ones(env.num_envs, dtype=bool)
    outcomes = np.zeros((env.num_envs, 2))
    for _ in range(config.max_episode_steps):
        actions = agent.actor_critic.action_distribution(agent._to_normalized_tensor(env.observations)).mean.numpy()
        _, _, terminated, truncated, info = env.step(actions)
        ended = active & (terminated | truncated)
        outcomes[ended] = np.column_stack((info['safe_success'], info['collided']))[ended]
        active[ended] = False
        if not active.any():
            break
    assert not active.any()
    success, collision = outcomes.reshape(len(levels), episodes, 2).mean(axis=1).T
    pd.DataFrame(dict(difficulty=levels, safe_success=success, collision_rate=collision,
                      episodes=episodes)).to_csv(path.with_name('difficulty_on.csv' if enabled else 'difficulty.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dimension', type=Path)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--methods', nargs='+', default=['cbf','cbf_learnability'])
    parser.add_argument('--filter', choices=['on','off','both'], default='both')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for method in args.methods:
        for path in sorted((args.dimension/method).glob('seed*/model.pt')):
            print(path, flush=True)
            for state in (('on','off') if args.filter == 'both' else (args.filter,)):
                probe(path, args.episodes, state == 'on')
