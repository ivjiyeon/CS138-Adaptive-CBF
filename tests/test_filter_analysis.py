from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.analyze_results import analyze_dimension, compare


class FilterAnalysisTests(unittest.TestCase):
    def test_v5_reference_requires_explicit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'study_staged'/'dim2'
            (root/'cbf_adaptive_v5').mkdir(parents=True)
            main = ['cbf', 'cbf_fixed', 'cbf_adaptive']
            with patch('src.analyze_results.check_seeds'), patch('src.analyze_results.compare') as compare_runs, patch('src.analyze_results.make_all_plots'), patch('src.analyze_results.write_stage_diagnostics') as diagnostics:
                for methods in (None, main + ['cbf_adaptive_v5']):
                    analyze_dimension(root, Path(tmp), methods)
                    for call in compare_runs.call_args_list[-2:]:
                        self.assertEqual(call.args[2], methods or main)
                    self.assertEqual(diagnostics.call_args.args[2], methods or main)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.methods = ['cbf', 'cbf_learnability']
        for i, method in enumerate(self.methods):
            folder = self.root/method/'seed0'
            folder.mkdir(parents=True)
            rows = [dict(split=split, category=split, filter=state,
                         safe_success=i if state == 'on' else 1-i,
                         goal_rate=1., collision_rate=0., violation_rate=0.,
                         timeout_rate=0., intervention_magnitude=0.)
                    for state in ('on','off') for split in ('seen','heldout')]
            pd.DataFrame(rows).to_csv(folder/'final_evaluation.csv', index=False)
            metrics = dict(step=[1,2,4], filter_on=[1,1,1])
            for split in ('seen','heldout'):
                metrics[split+'_safe_success'] = [0,0,i]
                metrics['off_'+split+'_safe_success'] = [0,0,1-i]
            pd.DataFrame(metrics).to_csv(folder/'metrics.csv', index=False)

    @patch('src.analyze_results.plot_paired')
    @patch('builtins.print')
    def test_selection_and_step_weighting(self, *_):
        for state, sign in [('on',1), ('off',-1)]:
            table = compare(self.root, self.root/state, self.methods, state).set_index('metric')
            self.assertEqual(table.loc['heldout_safe_success','delta'],sign)
            self.assertAlmostEqual(table.loc['heldout_auc','delta'], sign/3)

    @patch('src.analyze_results.plot_paired')
    @patch('builtins.print')
    def test_legacy_has_no_filtered_curves(self, *_):
        for path in self.root.glob('*/seed0/metrics.csv'):
            pd.read_csv(path).drop(columns=['filter_on']).to_csv(path,index=False)
        table = compare(self.root, self.root/'on', self.methods)
        self.assertNotIn('heldout_auc',table.metric.tolist())
        self.assertIn('heldout_safe_success',table.metric.tolist())

    def test_unpaired_seeds_rejected(self):
        (self.root/'cbf'/'seed0').rename(self.root/'cbf'/'seed1')
        with self.assertRaisesRegex(ValueError,'same seeds'):
            compare(self.root,self.root/'on',self.methods)

    @patch('src.analyze_results.make_all_plots')
    @patch('builtins.print')
    def test_ten_seed_method_means_and_missing_seed(self, *_):
        from src.analyze_results import analyze_dimension, STAGED_METHODS
        dimension = self.root/'dim2'
        template = self.root/'cbf'/'seed0'
        for i, method in enumerate(STAGED_METHODS):
            for j in range(10):
                folder = dimension/method/f'seed{j}'
                folder.mkdir(parents=True)
                value = .1*i + .05*j
                final = pd.read_csv(template/'final_evaluation.csv')
                final['safe_success'] = np.where(final['filter']=='on', value, 1-value)
                final.to_csv(folder/'final_evaluation.csv',index=False)
                metrics = pd.read_csv(template/'metrics.csv')
                for split in ('seen','heldout'):
                    metrics[split+'_safe_success'] = [0,value,value]
                    metrics['off_'+split+'_safe_success'] = [1,1-value,1-value]
                metrics.to_csv(folder/'metrics.csv',index=False)
        analyze_dimension(dimension,self.root/'out',expected_seeds=10)
        for state, expected in [('on',[.225,.325,.425]), ('off',[.775,.675,.575])]:
            output = self.root/'out'/f'filter_{state}'
            means = pd.read_csv(output/'method_averages.csv').set_index('method')
            self.assertEqual(list(means.index),list(STAGED_METHODS))
            self.assertTrue(means.num_seeds.eq(10).all())
            np.testing.assert_allclose(means.heldout_safe_success_mean,expected)
            np.testing.assert_allclose(means.heldout_safe_success_std,np.std(np.arange(10)*.05))
            curves = pd.read_csv(output/'learning_curve_averages.csv')
            np.testing.assert_allclose(curves.loc[curves.step==2,'seen_safe_success_mean'],expected)
            pairs = pd.read_csv(output/'paired.csv')
            self.assertEqual(len(pairs[pairs.metric=='heldout_safe_success']),3)
            self.assertTrue(pairs.seeds.eq(10).all())
        (dimension/'cbf_fixed'/'seed9').rename(self.root/'missing')
        with self.assertRaisesRegex(ValueError,'cbf_fixed missing seed9'):
            analyze_dimension(dimension,self.root/'out',expected_seeds=10)
