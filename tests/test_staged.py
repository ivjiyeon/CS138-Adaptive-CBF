import unittest
from types import SimpleNamespace

import numpy as np

from src.config import Category
from src.curricula.continuous_curriculum import DifficultyAnchors
from src.curricula.staged import STAGES, StagedCurriculum


ANCHORS = DifficultyAnchors(Category("easy", 2, (.4, .8), 0.), Category("hard", 9, (.8, 1.4), .3))


def model(mode="adaptive"):
    return StagedCurriculum(ANCHORS, mode, 41, window=10, variant="v1")


def record(sampler, index=0, **signals):
    row = dict(label=(index, sampler.generation), safe_success=True, reached_goal=True,
               goal_progress=1., timeout=False, violation_rate=0., violation_magnitude=0.,
               intervention_magnitude=0., steps=5)
    sampler.record({**row, **signals})


def review(sampler, **signals):
    for _ in range(10):
        record(sampler, **signals)
    sampler.update(.5)


class StagedTests(unittest.TestCase):
    def test_uniform_and_fixed(self):
        uniform, fixed = model('uniform'), model('fixed')
        for stage, mix in enumerate(STAGES):
            fixed.update(stage/5)
            uniform.update(stage/5)
            np.testing.assert_allclose(fixed.probs, np.repeat(mix/3, 3))
            np.testing.assert_allclose(uniform.probs, 1/9)

    def test_initial_and_stale_episodes(self):
        adaptive, fixed = model(), model('fixed')
        for _ in range(100):
            category, label = adaptive.sample()
            self.assertEqual((category,label),fixed.sample())
            self.assertLess(label[0],3)
        review(adaptive)
        adaptive.update(.99)
        self.assertEqual(adaptive.stage,0)
        review(adaptive)
        self.assertEqual(adaptive.stage,1)
        for _ in range(20):
            record(adaptive, label=label)
        self.assertEqual(len(adaptive.pending),0)

    def test_promotion_and_rollback(self):
        adaptive = model()
        for expected in range(1,5):
            review(adaptive)
            review(adaptive)
            self.assertEqual(adaptive.stage, expected)
            np.testing.assert_allclose(adaptive.probs.reshape(3,3).sum(1), STAGES[expected])
        for _ in range(2):
            review(adaptive,timeout=True,safe_success=False,reached_goal=False)
        self.assertEqual(adaptive.stage,3)

    def test_timeout_and_safety_gates(self):
        for signal in ('violation_rate','intervention_magnitude'):
            adaptive = model()
            for _ in range(2):
                review(adaptive, **{signal:.30})
            self.assertEqual(adaptive.stage,0)
        adaptive = model()
        for _ in range(2):
            for i in range(10):
                record(adaptive, timeout=i<3, reached_goal=i>=3, safe_success=i>=3)
            adaptive.update(.7)
        self.assertGreater(adaptive.competence,.75)
        self.assertEqual(adaptive.stage,0)

    def test_softmax_keeps_tier_mass_and_exploration(self):
        adaptive = model()
        for i in range(3):
            for _ in range(5):
                record(adaptive,i,violation_magnitude=float(i))
        adaptive.update(.9)
        self.assertGreater(adaptive.probs[2],adaptive.probs[0])
        self.assertGreaterEqual(adaptive.probs[0],.2/3)
        np.testing.assert_allclose(adaptive.probs[3:],0.)
        env = SimpleNamespace(episode_labels=[(0,0)],step_counts=[7])
        row = adaptive.log(env)
        self.assertEqual(sum(v for k,v in row.items() if k.startswith('steps_')),82)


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

    def test_independent_variants(self):
        v2,v3,v4 = [StagedCurriculum(ANCHORS,'adaptive',0,variant=v) for v in ('v2','v3','v4')]
        np.testing.assert_allclose(v2.probs[3:],0)
        np.testing.assert_allclose(v3.probs.reshape(3,3).sum(1),[.7,.2,.1])
        np.testing.assert_allclose(v4.probs,v3.probs)
        self.assertEqual((v4.beta,v4.history[0].maxlen),(3.,128))
        for m in [v3,v4]:
            for i in range(3):
                for _ in range(5):
                    record(m,i,violation_magnitude=i)
            m.update(.5)
        self.assertGreater(v4.probs[2],v3.probs[2])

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
        self.model = StagedCurriculum(ANCHORS, 'adaptive', 7, variant='v5')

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

    def test_equal_sampling_before_first_decision(self):
        v4 = StagedCurriculum(ANCHORS,'adaptive',7,variant='v4')
        for _ in range(20):
            self.assertEqual(self.model.sample(),v4.sample())


class V6Tests(unittest.TestCase):
    def test_matched_pool_and_promotion(self):
        from src.curricula.staged import EXPLORATORY_STAGES
        uniform, fixed, adaptive = [
            StagedCurriculum(ANCHORS, mode, 41, variant='v6')
            for mode in ('uniform', 'fixed', 'adaptive')
        ]
        np.testing.assert_allclose(uniform.probs, np.full(24, 1/24))
        for stage, mix in enumerate(EXPLORATORY_STAGES):
            fixed.update(stage / 5)
            np.testing.assert_allclose(fixed.probs, np.repeat(mix / 8, 8))
            self.assertEqual(adaptive.stage, stage)
            np.testing.assert_allclose(adaptive.probs.reshape(3, 8).sum(1), mix)
            for _ in range(2):
                adaptive.review_batch(batch(per_tier=16), 16, 48000)
                adaptive.update(stage / 5)
        for _ in range(2):
            adaptive.review_batch(batch(2, 16, 16), 16, 48000)
        self.assertEqual(adaptive.stage, 3)

    def test_weakness_and_prerequisite(self):
        m = StagedCurriculum(ANCHORS, 'adaptive', 42, variant='v6')
        # One moderate weakness on easy, one severe timeout cluster on hard.
        rows = batch(0, 1, 16)
        for row in rows[36:38]:
            row.update(safe_success=False, reached_goal=False, timeout=True, goal_progress=0.)
        m.review_batch(rows, 16, 48000)
        m.update(.1)
        prob = m.probs.reshape(3, 8)
        self.assertGreater(prob[0, 0], prob[0, 1])
        self.assertGreater(prob[1, 2], prob[1, 1])
        self.assertTrue(np.all(prob > 0))
        self.assertAlmostEqual(prob.sum(), 1.)

    def test_probe_coverage(self):
        from src.config import EnvConfig
        from src.curricula.stage_probes import evaluate_stage

        class Stationary:
            def select_actions(self, observations, deterministic):
                return np.zeros((len(observations), 2)), None, None

        sampler = StagedCurriculum(ANCHORS, 'adaptive', 42, variant='v6')
        config = EnvConfig(policy_memory=True, max_episode_steps=5)
        evaluate_stage(sampler, config, Stationary(), 8, 42, .5)
        np.testing.assert_allclose(sampler.skill_metrics[:, :, 3], np.ones((3, 8)))
        self.assertEqual(sampler.probe_episode_steps, 120)

    def test_layout_certification(self):
        from src.config import EnvConfig
        from src.curricula.skills import skill_task
        from src.layouts import feasible_route, has_clear_route
        from src.vector_env import VectorizedCBFNavEnv
        cfg = EnvConfig(certify_eval_routes=True)
        tasks = [skill_task(i) for i in range(24)]
        env = VectorizedCBFNavEnv(cfg, num_envs=24, categories=tasks, seed=17,
                                  category_sampler=lambda i: (tasks[i], i))
        for i, task in enumerate(tasks):
            valid = env.obstacle_valid[i]
            self.assertEqual(env.families[i], task.name)
            self.assertEqual(valid.sum(), task.num_obstacles)
            args = (env.positions[i], env.goal_positions[i], env.obstacle_centers[i, valid],
                    env.obstacle_radii[i, valid], cfg)
            self.assertTrue(feasible_route(*args))
            if i == 21:
                self.assertFalse(has_clear_route(*args))
        centers = np.array([[0., y] for y in range(-5, 6)])
        self.assertFalse(feasible_route(np.array([-4., 0.]), np.array([4., 0.]),
                                        centers, np.ones(11), cfg))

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
