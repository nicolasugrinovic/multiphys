import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from metrics import compute_metrics as metrics
from metrics.metrics_mp import compute_metrics_mp


class PosePairTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.people = []
        for i in range(2):
            gt = rng.normal(size=(8, 72))
            pred = gt + rng.normal(scale=0.01 * (1 + i), size=gt.shape)
            self.people.append(dict(gt_jpos=gt, pred_jpos=pred))

    def test_pose_report_keeps_both_tracks_without_mesh_parameters(self):
        self.people[0]["smpl_pred"] = {}
        expected = compute_metrics_mp(self.people)["pampjpe_per_fr"].numpy().mean(1)
        args = SimpleNamespace(data_name="chi3d", exp_name="test", metric_type="pose_mp",
                               threshold=0.1, filter_seq=None, use_wbpos=False, use_smpl_gt=False)
        with tempfile.TemporaryDirectory() as root:
            with patch.object(metrics, "get_emb_paths", return_value=(root, ["s02"], root, root)), \
                    patch.object(metrics, "get_sequences_intersection_v2", return_value={"trial"}), \
                    patch.object(metrics, "read_pickle", return_value={"trial": self.people}):
                metrics.compute_metrics_main(args)
            report = pd.read_csv(Path(root) / "metrics/baseline/per_frame_mp/trial.csv")
            np.testing.assert_allclose(report["pampjpe_per_fr"], expected, rtol=1e-6)

    def test_wrong_number_of_people(self):
        for count in (1, 3):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "trial.*two people"):
                compute_metrics_mp([self.people[0]] * count, key="trial")

    def test_missing_ground_truth(self):
        del self.people[1]["gt_jpos"]
        with self.assertRaisesRegex(ValueError, "trial.*person 1.*gt_jpos"):
            compute_metrics_mp(self.people, key="trial")

    def test_wrong_joint_count_cannot_change_frame_count(self):
        for person in self.people:
            for field in ("pred_jpos", "gt_jpos"):
                person[field] = person[field][:, :36]
        with self.assertRaisesRegex(ValueError, "trial.*pred_jpos"):
            compute_metrics_mp(self.people, key="trial")

    def test_common_time_range_and_joint_layout(self):
        for person in self.people:
            person["gt_jpos"] = person["gt_jpos"][:7].reshape(7, 24, 3)
        results = compute_metrics_mp(self.people)
        for name in ("pampjpe_per_fr", "ga_jmse_per_fr", "fa_jmse_per_fr"):
            self.assertEqual(results[name].shape, (7, 2))
