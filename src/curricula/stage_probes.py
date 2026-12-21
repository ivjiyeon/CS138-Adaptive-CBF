"""Complete independent, tier-balanced reviews without consuming training RNG."""
import numpy as np

from src.curricula.continuous_curriculum import interpolate_category
from src.curricula.skills import skill_task
from src.vector_env import VectorizedCBFNavEnv


def evaluate_stage(sampler, config, agent, per_tier, seed, structured_fraction):
    # Use fresh, matched layouts across methods, independent of held-out seeds.
    bank, noise = np.random.SeedSequence([723411, seed, sampler.reviews]).spawn(2)
    rng = np.random.default_rng(bank)
    n = len(sampler.tiers) * per_tier
    if sampler.variant == "v6":
        if per_tier % sampler.width:
            raise ValueError("V6 needs balanced skill probes")
        tasks = [skill_task(i // (per_tier // sampler.width)) for i in range(n)]
    else:
        levels = (np.arange(n) + rng.random(n)) / n
        tasks = [interpolate_category(level, sampler.anchors) for level in levels]
    env = VectorizedCBFNavEnv(config, num_envs=n, categories=tasks,
                               category_sampler=lambda i: (tasks[i], i//per_tier),
                               structured_fraction=structured_fraction, seed=rng)
    outcomes = {}
    for step, step_seed in enumerate(noise.spawn(config.max_episode_steps), start=1):
        # Auto-resets consume different numbers of draws across policies. Restore
        # a shared noise stream each step, and ignore all replacement episodes.
        env.random_generator = np.random.default_rng(step_seed)
        actions, _, _ = agent.select_actions(env.observations, deterministic=True)
        *_, info = env.step(actions)
        for ep in info["finished_episodes"]:
            outcomes.setdefault(ep["env_index"], ep)
        if len(outcomes) == n:
            sampler.review_batch(list(outcomes.values()), per_tier, step*n)
            return
    raise RuntimeError("Stage review ended without all terminal outcomes")
