import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from metrics import compute_metrics as metrics


class EvaluationCoverageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(data_name='chi3d', exp_name='experiment',
                                    metric_type='phys', filter_seq=None, threshold=0.01,
                                    use_wbpos=False, use_smpl_gt=False)

    def evaluate(self, selected=None, metric='phys'):
        self.args.filter_seq = selected
        self.args.metric_type = metric
        paths = (self.root, ['s02', 's03'], self.root, self.root)
        common = [{'s02_A', 's02_B'}, {'s03_A', 's03_B'}]
        people = [{'pred_vertices': 1}, {'pred_vertices': 3}]
        prepared = [{'s02_A': people, 'excluded': people}, {'s03_B': people}]
        with patch.object(metrics, 'get_emb_paths', return_value=paths), \
                patch.object(metrics, 'get_sequences_intersection_v2', side_effect=common), \
                patch.object(metrics, 'read_pickle', side_effect=prepared), \
                patch.object(metrics, 'compute_phys_metrics', return_value={'skate': 2}):
            return metrics.compute_metrics_main(self.args)

    def test_count_evaluated_sequences_across_subjects_once(self):
        _, keys, means = self.evaluate()
        self.assertEqual(keys, {'s02_A', 's03_B'})
        self.assertEqual(means['skate'], 2)

    def test_filtered_subset(self):
        _, keys, _ = self.evaluate('s02_A')
        self.assertEqual(keys, {'s02_A'})

    def test_empty_selection_preserves_reports(self):
        self.evaluate()
        reports = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertTrue(reports)
        for name in ('unknown', 'excluded', 's02_B'):
            for metric in ('phys', 'sdf'):
                with self.subTest(name=name, metric=metric):
                    with self.assertRaisesRegex(ValueError, name):
                        self.evaluate(name, metric)
                    self.assertEqual(reports, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
