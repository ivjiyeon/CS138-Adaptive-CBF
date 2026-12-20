import unittest
import numpy as np
from src.config import Category
from src.curricula.continuous_curriculum import DifficultyAnchors
from src.curricula.progress import ProgressCurriculum


def sampler(mode):
    anchors = DifficultyAnchors(Category('easy',2,(.4,.8),0), Category('hard',9,(.8,1.4),.3))
    return ProgressCurriculum(anchors, 3, 200, .5, .15, .5, mode, 17)


class ProgressTests(unittest.TestCase):
    def test_matching_and_independent_axes(self):
        uniform, adaptive = sampler('uniform'), sampler('learnability')
        samples = [uniform.sample() for _ in range(100)]
        self.assertEqual(samples, [adaptive.sample() for _ in range(100)])
        self.assertTrue(any(i != j != k for _, (i,j,k) in samples))
        for category, label in samples:
            if category.num_obstacles < 5:
                self.assertNotEqual(uniform.family(label, category.num_obstacles, uniform.rng), 'trap')

    def test_progress_forgetting_and_warmup(self):
        model = sampler('learnability')
        for i, values in enumerate(([0]*10+[1]*10, [1]*10+[0]*10, [1,0]*10)):
            for success in values:
                model.record(dict(label=(i,0,0),family='random',safe_success=success))
        model.update(.1)
        np.testing.assert_allclose(model.probs,1/3)
        model.update(.2)
        a,b,c = model.probs[0]
        self.assertGreater(a,b)
        self.assertGreater(b,c)
        self.assertGreaterEqual(c,.5/3)
        np.testing.assert_allclose(model.probs.sum(axis=1),1)
        model.update(.8)
        self.assertEqual(model.epsilon,.6)
        self.assertLess(model.probs[0,0],a)

    def test_paired_probe_gap_and_forgetting(self):
        model = sampler('cbf_progress')
        labels = [(i,i,i) for i in range(3)]
        model.observe_probes(labels, ['random']*3, [1,1,0], [0,1,0])
        model.update(.4)
        self.assertAlmostEqual(model.gap[0,0],.2)
        self.assertGreater(model.probs[0,0],model.probs[0,1])
        model.observe_probes(labels, ['random']*3, [0,0,1], [0,0,1])
        model.update(.5)
        self.assertGreater(model.probs[0,2],model.probs[0,1])
        self.assertGreater(model.probs[0,1],model.probs[0,0])

    def test_exposure_includes_live_steps_without_double_counting(self):
        from types import SimpleNamespace
        model = sampler('learnability')
        label = (0,1,2)
        model.record(dict(label=label, family='detour', safe_success=True, steps=10))
        env = SimpleNamespace(episode_labels=[label], families=['gate'], step_counts=[4])
        data = model.log(env)
        self.assertEqual(data,model.log(env))
        for key in ('difficulty_bin0','radius_bin1','noise_bin2'):
            self.assertEqual(data['steps_'+key],14)
            self.assertEqual(data['episodes_'+key],1)
        self.assertEqual(data['steps_gate_bin0'],4)
        self.assertEqual(data['steps_detour_bin0'],10)

    def test_probe_bank_isolated_and_repeatable(self):
        from src.curricula.progress import paired_probes
        from src.config import EnvConfig

        class Agent:
            def __init__(self):
                self.observations = []

            def select_actions(self, obs, deterministic):
                self.observations.append(obs.copy())
                return np.zeros((len(obs),2)), None, None

        model = sampler('cbf_progress')
        agent = Agent()
        paired_probes(model, EnvConfig(max_episode_steps=2), agent, 4, 44)
        np.testing.assert_array_equal(agent.observations[0],agent.observations[2])
        self.assertEqual(model.probe_steps,48)
        self.assertEqual(model.sample(),sampler('cbf_progress').sample())
