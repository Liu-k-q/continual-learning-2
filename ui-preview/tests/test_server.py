import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

WEB = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('facade_viewer', WEB / 'server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class RecordsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = server.index()['records']
        def get(method, seed=0):
            item = next(r for r in cls.records if r.get('dataset') == 'embodied_ego' and r.get('seed') == seed and r.get('method') == method)
            return server.detail(item['id'])
        cls.facade = get('facade')
        cls.baseline = get('baseline_a')
        cls.other_seed = get('baseline_a', 1)

    def test_values_are_source_values(self):
        r = self.facade
        self.assertEqual(r['result']['average_accuracy'], .367)
        self.assertEqual(r['totalComponents'], 890)
        self.assertEqual(r['result']['accuracy_matrix'][-1][0], .35)
        self.assertIsNone(r['result']['accuracy_matrix'][0][1])
        self.assertTrue(r['complete'])

    def test_mapping_matches_experiment_order(self):
        r = self.facade
        self.assertTrue(r['mapping']['verified'])
        self.assertEqual(r['tasks'][0]['labels'], ['action_store_phillips_screwdriver', 'action_adjust_drive_shaft', 'action_pick_up_drive_shaft', 'action_hold_gearbox_housing', 'action_place_phillips_screwdriver'])
        self.assertEqual(len(r['tasks'][0]['samples']), 100)
        self.assertEqual(len(set(v for t in r['tasks'] for v in t['labels'])), 50)
        self.assertFalse(r['samplePredictions'])

    def test_comparison_and_mismatch(self):
        c = server.compare(self.facade, self.baseline)
        self.assertTrue(c['compatible'])
        self.assertAlmostEqual(c['componentReduction'], 70/960)
        self.assertAlmostEqual(c['accuracyDifferencePoints'], -.2)
        bad = server.compare(self.facade, self.other_seed)
        self.assertFalse(bad['compatible'])
        self.assertIsNone(bad['componentReduction'])
        self.assertIn('seed', [d['field'] for d in bad['differences']])

    def test_missing_config_or_mapping_blocks_comparison(self):
        b = copy.deepcopy(self.baseline)
        del b['config']['rank']
        self.assertFalse(server.compare(self.facade, b)['compatible'])
        b = copy.deepcopy(self.baseline)
        b['mapping']['verified'] = False
        self.assertFalse(server.compare(self.facade, b)['compatible'])

    def test_nonfinite_is_missing_not_zero(self):
        self.assertEqual(server.clean([math.nan, 'NaN', 0, .5, math.inf]), [None, None, 0, .5, None])

    def test_corrupt_and_partial_records(self):
        temp_root = WEB / 'screenshots'
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            p = Path(directory)/'bad.json'
            p.write_text('{broken', encoding='utf8')
            with patch.object(server, 'paths', return_value=iter([p])):
                self.assertEqual(server.index()['records'][0]['status'], 'invalid')
            raw=json.loads((server.ROOT/self.facade['source']).read_text(encoding='utf8'))
            raw['results']['facade']['accuracy_matrix'] = [[.35]]
            p.write_text(json.dumps(raw), encoding='utf8')
            partial = server.load(p)
            self.assertFalse(partial['complete'])
            partial['mapping'] = self.facade['mapping']
            self.assertFalse(server.compare(partial,self.baseline)['compatible'])
            raw['results']['facade'] = None
            p.write_text(json.dumps(raw), encoding='utf8')
            with self.assertRaises(ValueError): server.load(p)


if __name__ == '__main__':
    unittest.main()
