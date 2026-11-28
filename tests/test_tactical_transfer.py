import json
from pathlib import Path
import tempfile
import unittest

from importlib.util import find_spec

if find_spec('numpy') is not None:
    import numpy as np

    from patchwork_automaton.replay.tactical_transfer import compare_games, compare_puzzles


@unittest.skipUnless(find_spec('numpy'), 'Requires the neural extra')
class TransferTests(unittest.TestCase):
    def protocol(self):
        return dict(catalog_sha256='a'*64, runtime=dict(library_sha256='b'*64,
            binding_sha256='c'*64, encoder_library_sha256='d'*64, schema_sha256='e'*64))

    def test_game_key_keeps_both_ordered_seats_and_their_bound_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for arm in ('left', 'right'):
                directory = Path(tmp) / arm
                directory.mkdir()
                (directory / 'protocol.json').write_text(json.dumps(self.protocol()))
                paths.append(directory / 'games.jsonl')
            row = dict(seed=42, learner_seat=0, starting_player='P0', opponent_checkpoint_sha256='f'*64,
                       decks=[['Forest', 'Grizzly Bears'], ['Island', 'Cancel']], deck_variants=['g1', 'u1'],
                       policy_temperature=.5, status='win', winner_seat=0)
            def run(changed, pattern):
                paths[0].write_text(json.dumps(row)+'\n')
                paths[1].write_text(json.dumps(changed)+'\n')
                with self.assertRaisesRegex(ValueError, pattern):
                    compare_games(*paths, np.random.default_rng(1), 10)
            run(dict(row, decks=[['Forest', 'Llanowar Elves'], row['decks'][1]]), 'different schedules')
            run(dict(row, decks=list(reversed(row['decks']))), 'different schedules')
            run(dict(row, deck_variants=['g2', 'u1']), 'different schedules')
            run(dict(row, deck_variants=None, variant_ids=['g1', 'u1']), 'Inconsistent ordered')
            run(dict(row, deck_manifest_sha256='1'*64), 'catalogue differs')
            run(dict(row, decks=['family A', 'family B'], deck_variants=None), 'alias needs')
            right_protocol = paths[1].parent / 'protocol.json'
            p = self.protocol()
            p['runtime']['binding_sha256'] = '0'*64
            right_protocol.write_text(json.dumps(p))
            run(row, 'Incompatible full-game protocols: runtime')
            right_protocol.write_text(json.dumps(dict(self.protocol(), catalog_sha256='2'*64)))
            run(row, 'Incompatible full-game protocols: catalog')
            right_protocol.write_text(json.dumps(dict(catalog_sha256='a'*64)))
            run(row, 'pinned native runtime')
            right_protocol.write_text(json.dumps(dict(self.protocol(), catalog_sha256='family labels')))
            run(row, 'SHA-256 for deck catalogue')
            right_protocol.unlink()
            run(row, 'sibling protocol')

    def test_comparison_pairs_identical_deals_and_reports_incomplete_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'{arm}.jsonl' for arm in ['replay', 'mixed']]
            (Path(tmp) / 'protocol.json').write_text(json.dumps(self.protocol()))
            common = dict(starting_player='P0', learner_seat=0, decks=['family A', 'family B'],
                          variant_ids=['concrete A', 'concrete B'], opponent_checkpoint_sha256='f'*64,
                          policy_temperature=.5)
            for arm, path in enumerate(paths):
                outcomes = [dict(seed=12, status='win', winner_seat=0 if arm else 1),
                            dict(seed=13, status='draw', winner_seat=None),
                            dict(seed=14, status='cutoff', reason='turn_limit')]
                path.write_text(''.join(json.dumps(dict(common, **line)) + '\n' for line in outcomes))
            result = compare_games(*paths, np.random.default_rng(42), 100)
            self.assertEqual(result['both_natural'], 2)
            self.assertEqual(result['incomplete_pairs'], 1)
            self.assertEqual(result['score_difference'], .5)
            self.assertEqual(result['all_scheduled_difference_bounds'], [0, 2/3])
            path.write_text(json.dumps(dict(common, seed=12, status='loss', winner_seat=1))+'\n')
            with self.assertRaisesRegex(ValueError, 'different schedules'):
                compare_games(*paths, np.random.default_rng(42), 100)

    def test_missing_families_leave_predeclared_macro_unestimated(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = dict(source_manifest_sha256='shared', runtime={}, encoder_fingerprint='schema',
                            checkpoint_sha256='p', score_temperature=.5, scored_partitions=['validation'],
                            families=['combat', 'stack'])
            (directory / 'dataset.json').write_text(json.dumps(manifest))
            rows = [dict(partition='validation', family='combat', parent_id='x',
                         variant=variant, prefix_length=0, pair_kind=kind, accepted_probability=.5)
                    for variant, kind in [('base', 'base'), ('pressure', 'flip')]]
            (directory / 'scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result = compare_puzzles(directory, directory, 'validation', np.random.default_rng(1), 100)
            self.assertIsNone(result['equal_family_mean_difference'])
            self.assertEqual(result['by_family']['combat']['replay'], .25)
            self.assertEqual(result['by_family']['combat']['difference'], 0)
            self.assertEqual(result['missing_families'], ['stack'])
            self.assertEqual(result['all_informative_roots']['by_family']['combat']['replay'], .5)
