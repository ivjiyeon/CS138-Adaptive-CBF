from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.diagnostics.calibrate_stages import summarize


class CalibrationTests(unittest.TestCase):
    def test_repeated_ppo_rows_give_one_observation_per_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trial'/'dim2'/'cbf_adaptive'/'seed9'/'curriculum.csv'
            path.parent.mkdir(parents=True)
            pd.DataFrame(dict(step=[0,100,150,200], review_count=[0,1,1,2],
                              stage=[0,0,0,1], review_stage=0, variant_id=5, review_tier=0,
                              review_timeout=[0,.25,.25,.125], competence=.8,
                              review_safe_success=.75, review_violation_rate=.1,
                              review_intervention_magnitude=.01)).to_csv(path,index=False)
            summary, checks = summarize(path)
            self.assertEqual(summary['reviews'],2)
            self.assertEqual(summary['first_stage_1'],200)
            self.assertEqual(checks[0]['timeout_failures'],1)
            self.assertEqual(checks[0]['mean_timeout'],.1875)
