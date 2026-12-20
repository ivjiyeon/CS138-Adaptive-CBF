import unittest
from types import SimpleNamespace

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
