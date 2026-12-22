from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.config import EnvConfig
from src.env import CBFNavEnv
from src.visualization.policy_comparison import plot_final_policies


class PolicyComparisonTests(TestCase):
    @patch("src.visualization.policy_comparison.load_trained_policy")
    def test_matched_grid(self, load):
        class Stationary:
            def select_action(self, obs, deterministic):
                return [0., 0.], None, None

        load.side_effect = lambda path: (Stationary(), CBFNavEnv(EnvConfig(max_episode_steps=2)))
        methods = ["cbf", "cbf_fixed", "cbf_adaptive"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (1, 3):
                image = plot_final_policies(root, root, methods, "on", n)
                self.assertTrue(Path(image).is_file())
                data = pd.read_csv(root/"final_policies.csv")
                self.assertEqual(len(data), 3*n)
                self.assertEqual(data.method.unique().tolist(), methods)
                self.assertTrue((data.groupby("layout_seed").method.nunique() == 3).all())
                self.assertTrue((data.outcome == "Timeout").all())
