import json
from pathlib import Path
import tempfile
import unittest

from importlib.util import find_spec

if find_spec('numpy') is not None:
    import numpy as np

    from patchwork_automaton.replay.tactical_learning import action_masks, index_parents, training_shards, summarize, FORMAT
    from patchwork_automaton.replay.hartford_native_features import VERSION


@unittest.skipUnless(find_spec('numpy'), 'Requires the neural extra')
class TacticalLabelTests(unittest.TestCase):
    def test_semantic_mask_credits_equivalent_moves_and_excludes_funding(self):
        first = {'kind': 'Attack', 'card': 8}
        second = {'kind': 'Attack', 'card': 2}
        finish = {'kind': 'FinishAttackers'}
        funding = {'kind': 'TapMana', 'card': 9}
        positive, eligible = action_masks({}, [second, funding, finish, first], {
            'accepted_actions': [first, second], 'graded_actions': [first, finish, second]})
        np.testing.assert_array_equal(positive, [True, False, False, True])
        np.testing.assert_array_equal(eligible, [True, False, True, True])

    def test_rejects_an_ungraded_strategic_option(self):
        actions = [{'kind': 'Pass'}, {'kind': 'AnnounceCast', 'card': 3}]
        with self.assertRaisesRegex(ValueError, 'complete strategic'):
            action_masks({}, actions, {'accepted_actions': [actions[0]], 'graded_actions': [actions[0]]})

    def test_rejects_inaccessible_positive(self):
        with self.assertRaisesRegex(ValueError, 'outside eligible'):
            action_masks({}, [{'kind': 'Pass'}], {'accepted_actions': [{'kind': 'PlayLand', 'card': 1}]})

    def test_pair_scores_count_only_confirmed_flips_with_informative_roots(self):
        common = dict(partition='validation', family='combat', parent_id='p', holdout_axis='structure_only',
                      structure='mixed', weight=.25, greedy_accepted=True, strategic_accepted_probability=.8)
        rows = [dict(common, variant='base', pair_kind='base', prefix_length=0, accepted_probability=.8),
                dict(common, variant='pressure', pair_kind='flip', prefix_length=0, accepted_probability=.5),
                dict(common, variant='pressure', pair_kind='flip', prefix_length=1, accepted_probability=.1),
                dict(common, variant='seat_swap', pair_kind='invariance', prefix_length=0, accepted_probability=.2)]
        result = summarize(rows)['validation']['combat']
        self.assertEqual(result['confirmed_flip_pairs'], 1)
        self.assertEqual(result['both_roots_greedy_accepted'], 1.)
        self.assertAlmostEqual(result['both_roots_accepted_probability'], .4)

    def test_holdout_scores_separate_axes_and_count_distinct_parents(self):
        from patchwork_automaton.replay.tactical_dataset import partition_and_axis, partition_for
        for structure in range(100):
            for cards in range(100):
                # Exhaustively preserve the original partition over the 100 x 100 buckets.
                x, y = (f'{n:08x}' for n in (structure, cards))
                test = min(structure, cards) < 5
                val = any(5 <= n < 10 for n in (structure, cards))
                old = None if test and val else 'test' if test else 'validation' if val else 'training'
                self.assertEqual(partition_for(x, y), old)
        axis = lambda s, c: partition_and_axis(f'{s:08x}', f'{c:08x}')[1]
        self.assertEqual([axis(5,10), axis(10,5), axis(5,9), axis(10,99)],
                         ['structure_only', 'card_combination_only', 'both', 'neither'])
        common = dict(partition='validation', family='combat', structure='air', greedy_accepted=True,
                      strategic_accepted_probability=.5, prefix_length=0, pair_kind='base', variant='base')
        rows = [dict(common, parent_id=parent, weight=weight, holdout_axis=held, accepted_probability=prob)
                for parent, weight, held, prob in [('p', .5, axis(5,11), .2), ('p', .5, axis(5,11), .6),
                                                    ('q', 1., axis(6,10), .8), ('r', 1., axis(13,6), .1)]]
        out = summarize(rows)['validation']['combat']['by_holdout_axis']
        self.assertEqual(out['structure_only']['independent_parents'], 2)
        self.assertAlmostEqual(out['structure_only']['accepted_probability'], .6)
        self.assertAlmostEqual(out['card_combination_only']['accepted_probability'], .1)
        self.assertEqual(out['both']['independent_parents'], 0)
        self.assertIsNone(out['both']['accepted_probability'])

    def test_factored_x_credits_each_optimal_leaf_and_scores_the_full_amount(self):
        from types import SimpleNamespace
        from patchwork_automaton.backends.rustmage import action_options
        from patchwork_automaton.replay.tactical_x_policy import x_factors, joint_x_score

        class Encoder:
            allow_concede = False

            def encode(self, view, *, choices, **extra):
                return SimpleNamespace(arrays={'_compact': choices})

        domain = {'minimum': 0, 'maximum': 2**32 - 1}
        raw = dict(actions=[dict(kind='Concede')], x_choice={'intervals':[domain]})
        view = SimpleNamespace(decision=SimpleNamespace(options=action_options(raw)))
        values = (4, 5, 41, 42, 444)
        label = dict(accepted_actions=[dict(kind='ChooseX', value=n) for n in values], x_domain=domain)
        nodes = x_factors(Encoder(), view, label)
        self.assertLess(len(nodes), len(values) * 10)
        scores = {}
        for path, (_, accepted, eligible) in nodes.items():
            self.assertTrue(np.all(eligible))
            uniform = np.full(len(accepted), 1. / len(accepted))
            scores[path] = (accepted, uniform, uniform)
        mass, conditional, greedy = joint_x_score(scores)
        self.assertAlmostEqual(mass, 5 / (5 * 10**9), places=18)
        self.assertEqual(mass, conditional)
        self.assertFalse(greedy)

    def test_parent_isolation_in_source_and_packed_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'records.jsonl'
            rows = [dict(parent_id='p', family='combat', partition=p) for p in ('training', 'test')]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'multiple partitions'):
                index_parents(path)
            path.write_text(json.dumps(dict(format=FORMAT, representation=VERSION,
                encoder_fingerprint='fake', shards=[
                    dict(partition=p, parents=['parent']) for p in ('validation', 'test')])))
            with self.assertRaisesRegex(ValueError, 'leaks'):
                training_shards(path, 'fake')


if __name__ == '__main__':
    unittest.main()
