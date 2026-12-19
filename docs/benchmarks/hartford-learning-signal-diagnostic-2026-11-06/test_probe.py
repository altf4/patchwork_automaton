"""Focused contracts for the retained-data actor-signal positive control."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('learning_signal_probe', Path(__file__).with_name('probe.py'))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def dataset():
    rows = []
    decks = [f'deck-{i}' for i in range(10)]
    for learner in decks:
        for opponent in decks:
            for seat, start in ((0, 'P0'), (0, 'P1'), (1, 'P0'), (1, 'P1')):
                for repeat in range(5):
                    index = len(rows)
                    rows.append(dict(index=index, seed=722611060000 + index,
                        partition='validation' if repeat == 4 else 'training', status='win',
                        learner_deck=learner, opponent_deck=opponent,
                        learner_seat=seat, starting_player=start))
    return dict(games=rows)


class SelectionTests(unittest.TestCase):
    def test_exact_first_repetition_and_whole_game_holdout(self):
        original = dataset()
        selected = probe.select_games(original)
        self.assertEqual([r['index'] for r in selected['training']], list(range(0, 2000, 5)))
        self.assertEqual([r['index'] for r in selected['validation']], list(range(4, 2000, 5)))
        self.assertIs(selected['training'][0], original['games'][0])
        self.assertEqual({r['learner_deck'] for r in selected['training']}, {f'deck-{i}' for i in range(10)})

    def test_source_dataset_is_not_mutated(self):
        original = dataset(); before = copy.deepcopy(original)
        probe.select_games(original)
        self.assertEqual(original, before)

    def test_missing_duplicate_or_reordered_identity_is_rejected(self):
        variants = []
        short = dataset(); short['games'].pop(); variants.append(short)
        duplicate = dataset(); duplicate['games'][1]['index'] = 0; variants.append(duplicate)
        reordered = dataset(); reordered['games'][0], reordered['games'][1] = reordered['games'][1], reordered['games'][0]; variants.append(reordered)
        for value in variants:
            with self.subTest(size=len(value['games'])), self.assertRaises(ValueError):
                probe.select_games(value)

    def test_changed_seed_split_or_failed_attempt_is_rejected(self):
        for key, value in (('seed', 0), ('partition', 'validation'), ('status', 'failed')):
            source = dataset(); source['games'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.select_games(source)

    def test_missing_deck_or_duplicate_cell_is_rejected(self):
        source = dataset()
        for row in source['games']:
            if row['learner_deck'] == 'deck-9': row['learner_deck'] = 'deck-0'
        with self.assertRaises(ValueError):
            probe.select_games(source)


class ObjectiveTests(unittest.TestCase):
    def test_ratio_one_has_same_logit_gradient_as_cross_entropy(self):
        logits = np.asarray([-.4, .7, .2], np.float64)
        def logp(z):
            shifted = z - np.max(z)
            return shifted - np.log(np.exp(shifted).sum())
        target = 1; old = logp(logits)[target]; epsilon = 1e-6
        ce_gradient, ratio_gradient = [], []
        for i in range(len(logits)):
            delta = np.zeros_like(logits); delta[i] = epsilon
            high = probe.synthetic_terms(logp(logits + delta)[target], old)
            low = probe.synthetic_terms(logp(logits - delta)[target], old)
            ce_gradient.append((high['cross_entropy'] - low['cross_entropy']) / (2 * epsilon))
            ratio_gradient.append((-high['unclipped_surrogate'] + low['unclipped_surrogate']) / (2 * epsilon))
        np.testing.assert_allclose(ratio_gradient, ce_gradient, rtol=1e-8, atol=1e-9)

    def test_positive_advantage_only_saturates_above_upper_ratio(self):
        ratios = np.asarray([.5, .9, 1., 1.1, 1.5])
        result = probe.synthetic_terms(np.log(ratios), np.zeros_like(ratios), .2)
        np.testing.assert_allclose(result['clipped_surrogate'], [.5, .9, 1., 1.1, 1.2])
        np.testing.assert_array_equal(result['clip_fraction'], [1., 0., 0., 0., 1.])
        np.testing.assert_array_equal(result['positive_advantage_flat'], [0., 0., 0., 0., 1.])

    def test_old_reference_is_frozen_and_changes_ratio(self):
        first = probe.synthetic_terms(np.log(.4), np.log(.2))
        refreshed = probe.synthetic_terms(np.log(.4), np.log(.4))
        self.assertAlmostEqual(float(first['ratio']), 2.)
        self.assertAlmostEqual(float(refreshed['ratio']), 1.)
        self.assertEqual(float(first['positive_advantage_flat']), 1.)

    def test_nonfinite_log_probability_or_invalid_clip_is_rejected(self):
        for chosen, old, clip in ((np.nan, 0., .2), (0., np.inf, .2), (0., 0., 0.), (0., 0., 1.)):
            with self.subTest(chosen=chosen, old=old, clip=clip), self.assertRaises(ValueError):
                probe.synthetic_terms(chosen, old, clip)


class MetricsTests(unittest.TestCase):
    def test_geometry_measures_delta_not_common_parameter_magnitude(self):
        a, b = np.asarray([1., 0.]), np.asarray([0., 1.])
        result = probe.geometry(a, b)
        self.assertEqual(result['cosine'], 0.)
        self.assertAlmostEqual(result['relative_delta'], np.sqrt(2))
        self.assertEqual(probe.geometry(np.zeros(2), np.zeros(2))['cosine'], None)

    def test_geometry_rejects_shape_or_finite_mismatch(self):
        for a, b in (([1], [1, 2]), ([np.nan], [1])):
            with self.assertRaises(ValueError): probe.geometry(a, b)

    def test_summary_retains_choice_weighted_game_sums_and_max_kl(self):
        result = probe.summary_from_arrays(
            {'cross_entropy': np.asarray([1., 3., 5.]), 'kl': np.asarray([.1, .2, .6])},
            [10, 10, 20], ['a', 'b', 'b'], ['Pass', 'Block', 'Block'], {10: 1010, 20: 1020})
        self.assertEqual(result['samples'], 3)
        self.assertEqual(result['cross_entropy'], 3.)
        self.assertAlmostEqual(result['mean_kl'], .3)
        self.assertEqual(result['max_state_kl'], .6)
        self.assertEqual(result['games'][0]['cross_entropy_sum'], 4.)
        self.assertEqual(result['games'][0]['samples'], 2)
        self.assertEqual(result['games'][0]['seed'], 1010)
        self.assertEqual(result['action_kinds']['Block']['samples'], 2)

    def test_summary_rejects_misaligned_and_nonfinite_arrays(self):
        for values in ({'ce': np.ones(2)}, {'ce': np.asarray([np.nan])}):
            with self.assertRaises(ValueError): probe.summary_from_arrays(values, [0], [0], [0])

    def test_bootstrap_uses_ratio_of_sums_and_pairing(self):
        a = [dict(index=1, seed=11, samples=1, cross_entropy_sum=1.),
             dict(index=2, seed=12, samples=3, cross_entropy_sum=9.)]
        b = [dict(index=2, seed=12, samples=3, cross_entropy_sum=3.),
             dict(index=1, seed=11, samples=1, cross_entropy_sum=0.)]
        result = probe.paired_bootstrap(a, b, seed=123, resamples=100)
        self.assertEqual(result['mean'], -1.75)
        self.assertEqual(result, probe.paired_bootstrap(a, b[::-1], seed=123, resamples=100))
        self.assertEqual(result['direction'], 'second_minus_first')

    def test_bootstrap_rejects_changed_seed_count_and_duplicate(self):
        a = [dict(index=1, seed=11, samples=1, cross_entropy_sum=1.)]
        for b in ([dict(a[0], seed=12)], [dict(a[0], samples=2)], [a[0], a[0]]):
            with self.assertRaises(ValueError): probe.paired_bootstrap(a, b, resamples=20)


if __name__ == '__main__':
    unittest.main()
