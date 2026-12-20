from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.analyze_results import compare


class FilterAnalysisTests(unittest.TestCase):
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
