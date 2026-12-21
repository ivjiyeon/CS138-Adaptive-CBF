import unittest

import numpy as np

from src.config import Category
from src.curricula.continuous_curriculum import DifficultyAnchors
from src.curricula.staged import STAGES, StagedCurriculum


ANCHORS = DifficultyAnchors(Category("easy", 2, (.4, .8), 0.), Category("hard", 9, (.8, 1.4), .3))


def model(mode="adaptive"):
    return StagedCurriculum(ANCHORS, mode, 41, window=10)


def record(sampler, index=0, **signals):
    row = dict(label=(index, sampler.generation), safe_success=True, reached_goal=True,
               goal_progress=1., timeout=False, violation_rate=0., violation_magnitude=0.,
               intervention_magnitude=0., steps=5)
    sampler.record({**row, **signals})


class StagedTests(unittest.TestCase):
    def test_uniform_and_fixed(self):
        uniform, fixed = model('uniform'), model('fixed')
        for stage, mix in enumerate(STAGES):
            fixed.update(stage/5)
            uniform.update(stage/5)
            np.testing.assert_allclose(fixed.probs, np.repeat(mix/3, 3))
            np.testing.assert_allclose(uniform.probs, 1/9)

def batch(failed_tier=None, failures=0, per_tier=10, tiers=3):
    outcomes = []
    for i in range(tiers*per_tier):
        tier = i//per_tier
        timeout = tier == failed_tier and i%per_tier < failures
        outcomes.append(dict(env_index=i, label=tier, safe_success=not timeout,
                             reached_goal=not timeout, goal_progress=1., timeout=timeout,
                             violation_rate=0., violation_magnitude=0., intervention_magnitude=0.,
                             steps=1000 if timeout else 10))
    return outcomes


class CompleteReviewTests(unittest.TestCase):
    def test_training_successes_cannot_advance_or_replace_slow_probes(self):
        m = StagedCurriculum(ANCHORS, "adaptive", 0)
        for _ in range(4):
            for _ in range(128):
                record(m)
            m.update(.9)
        self.assertEqual((m.stage, m.streak, m.reviews), (0,0,0))
        outcomes = batch(0,3)
        with self.assertRaises(ValueError):
            m.review_batch(outcomes[3:],10,300)
        with self.assertRaises(ValueError):
            m.review_batch(outcomes[3:]+outcomes[-3:],10,300)
        for _ in range(2):
            m.review_batch(outcomes,10,30000)
        self.assertGreater(m.competence,.75)
        self.assertEqual(m.last[3],.3)
        self.assertEqual(m.stage,0)
        self.assertEqual(m.probe_episode_steps,2*(3000+270))
        self.assertEqual(m.probe_steps,60000)

    def test_frontier_and_forgetting(self):
        m = StagedCurriculum(ANCHORS, "adaptive", 0)
        for _ in range(2):
            m.review_batch(batch(2,10),10,30000)
        self.assertEqual(m.stage,1)
        for _ in range(2):
            m.review_batch(batch(1,3),10,30000)
        self.assertEqual(m.review_tier,1)
        self.assertEqual(m.stage,1)
        for _ in range(2):
            m.review_batch(batch(0,7),10,30000)
        self.assertEqual(m.stage,0)

    def test_real_timeout_and_policy_memory(self):
        from src.config import EnvConfig
        from src.curricula.stage_probes import evaluate_stage

        class Stationary:
            def select_actions(self, observations, deterministic):
                assert deterministic
                np.testing.assert_allclose(observations[:, -2:],0)
                return np.zeros((len(observations),2)), None, None

        config = EnvConfig(policy_memory=True, max_episode_steps=5)
        for mode in ('uniform','fixed','adaptive'):
            m = StagedCurriculum(ANCHORS, mode, 42)
            baseline = StagedCurriculum(ANCHORS, mode, 42)
            evaluate_stage(m,config,Stationary(),4,42,.5)
            np.testing.assert_allclose(m.tier_metrics[:,3],1.)
            self.assertEqual(m.probe_episode_steps,60)
            self.assertEqual(m.sample(),baseline.sample())


class CalibratedReviewTests(unittest.TestCase):
    def setUp(self):
        self.model = StagedCurriculum(ANCHORS, 'adaptive', 7)

    def review(self, timeouts=0, **changes):
        tier = min(2, self.model.stage)
        episodes = batch(tier,timeouts,32)
        for ep in episodes:
            if ep['label'] == tier:
                ep.update(changes)
        self.model.review_batch(episodes,32,96000)

    def test_tier_timeout_boundary_and_fresh_cohorts(self):
        self.review(7)
        self.review(7)
        self.assertEqual(self.model.stage,0)
        self.review(5)
        self.assertEqual(self.model.stage,1)
        self.review(9)
        self.assertEqual(self.model.stage,1)
        self.review(8)
        self.assertEqual(self.model.stage,1)
        self.review(8)
        self.assertEqual(self.model.stage,2)
        self.assertEqual(self.model.pooled_timeout,.25)

    def test_cbf_failures_cannot_be_averaged_away(self):
        self.review()
        self.review(violation_rate=.21)
        self.review()
        self.assertEqual(self.model.stage,0)
        self.review(intervention_magnitude=.051)
        self.review()
        self.assertEqual(self.model.stage,0)
        self.review()
        self.assertEqual(self.model.stage,1)
        self.review(14)
        self.review(14)
        self.assertEqual(self.model.stage,0)

    def test_certified_eval_seed_repeatability(self):
        from src.config import EnvConfig, HELD_OUT_CATEGORIES
        from src.env import CBFNavEnv
        from src.layouts import feasible_route
        env = CBFNavEnv(EnvConfig(certify_eval_routes=True), categories=HELD_OUT_CATEGORIES)
        for i, task in enumerate(HELD_OUT_CATEGORIES):
            env.reset(seed=10000, options={"category": i})
            centers = env.obstacle_centers.copy()
            self.assertEqual(len(centers), task.num_obstacles)
            self.assertTrue(feasible_route(env.start_position, env.goal_position, centers,
                                           env.obstacle_radii, env.config))
            env.reset(seed=10000, options={"category": i})
            np.testing.assert_array_equal(centers, env.obstacle_centers)
