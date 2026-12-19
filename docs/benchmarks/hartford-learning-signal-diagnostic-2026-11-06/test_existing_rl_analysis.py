"""Meaningful invariants for reusing fixed native-PPO before/after evidence."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('existing_rl_analysis', Path(__file__).with_name('existing_rl_analysis.py'))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def fixture():
    before, after = [], []
    # Unequal choice counts force the estimator to use ratio-of-sums rather
    # than an unweighted average of per-game means. The third attempt has no
    # eligible samples, and must remain in the resampling population.
    for index, choices in enumerate((2, 6, 0)):
        a = dict(index=index, seed=100 + index, choices=choices, value_samples=choices)
        a.update({key: 0. for key in analysis.METRICS})
        b = dict(a)
        b.update({key: choices * (index + 1) for key in analysis.METRICS})
        before.append(a); after.append(b)
    def summarize(rows):
        counts = sum(r['choices'] for r in rows)
        return dict(games=rows, attempted_games=len(rows), choices=counts, value_samples=counts,
                    **{key: sum(r[key] for r in rows) / counts for key in analysis.METRICS})
    return summarize(before), summarize(after)


class ExistingPpoAnalysisTests(unittest.TestCase):
    def test_unequal_game_counts_use_ratio_of_sums(self):
        a, b = fixture()
        # Drop only the empty attempt in this numerical fixture to avoid a
        # valid all-empty bootstrap draw in a three-attempt toy population.
        for x in (a, b):
            x['games'] = x['games'][:2]; x['attempted_games'] = 2
        result = analysis.partition_change(a, b, resamples=100)
        self.assertAlmostEqual(result['metrics']['raw_return_gain']['change'], 1.75)
        self.assertEqual(result['attempted_games'], 2)

    def test_zero_sample_attempt_is_retained_in_identity_pairing(self):
        a, b = fixture()
        self.assertEqual(len(analysis.paired_rows(a['games'], b['games'])), 3)

    def test_row_order_does_not_change_paired_result(self):
        a, b = fixture()
        for x in (a, b):
            x['games'] = x['games'][:2]; x['attempted_games'] = 2
        expected = analysis.partition_change(a, b, resamples=100)
        b['games'].reverse()
        self.assertEqual(expected, analysis.partition_change(a, b, resamples=100))

    def test_changed_seed_or_denominator_is_rejected(self):
        for key, value in (('seed', 999), ('choices', 3), ('value_samples', 3)):
            a, b = fixture(); b['games'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                analysis.partition_change(a, b, resamples=100)

    def test_duplicate_or_missing_attempt_is_rejected(self):
        a, b = fixture()
        for rows in (b['games'][:-1], b['games'] + [b['games'][0]]):
            with self.assertRaises(ValueError):
                analysis.paired_rows(a['games'], rows)

    def test_nonfinite_numerator_is_rejected(self):
        a, b = fixture(); b['games'][0]['raw_return_gain'] = np.nan
        with self.assertRaises(ValueError):
            analysis.partition_change(a, b, resamples=100)

    def test_wrong_published_aggregate_is_rejected(self):
        a, b = fixture(); b['raw_return_gain'] += 1
        with self.assertRaises(ValueError):
            analysis.partition_change(a, b, resamples=100)

    def test_no_eligible_samples_is_rejected(self):
        a, b = fixture()
        for x in (a, b):
            for row in x['games']:
                row['choices'] = 0
        with self.assertRaises(ValueError):
            analysis.partition_change(a, b, resamples=100)


if __name__ == '__main__':
    unittest.main()
