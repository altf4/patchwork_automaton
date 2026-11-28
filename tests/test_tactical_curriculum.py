"""Regression checks for independent sampling, real decisions, and unknown draws."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patchwork_automaton.replay.tactical_dataset import FAMILIES, RecordValidator, generate_dataset, partition_for
from patchwork_automaton.replay.tactical_openings import develop, generate_opening, samples, solve_opening
from patchwork_automaton.replay.tactical_planning import generate_planning, solve_planning
from patchwork_automaton.replay.tactical_selection import generate_selection, solve_selection
from patchwork_automaton.replay.tactical_spells import generate_spell_setup, solve_spell
from patchwork_automaton.replay.tactical_setup import replay_setup

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class SamplingTests(unittest.TestCase):
    def test_reserved_groups_and_conflicting_holdouts(self):
        self.assertEqual(partition_for('00000001','0000000e'), 'test')
        self.assertEqual(partition_for('00000015','00000008'), 'validation')
        self.assertIsNone(partition_for('00000008','00000003'))
        self.assertEqual(len(FAMILIES),len(set(FAMILIES)))

    def test_exact_draw_probabilities(self):
        population = (2,1,1,0)
        rows, total = samples(population, 2)
        self.assertEqual(sum(w for _,w in rows), total)
        # A two-drop in hand needs a colored source and a second land.
        # Drawing two cards from (G,G,R,spell) yields three winning pairs.
        self.assertEqual(develop((0,0,1,0),population,(2,4),2), 3/6)
        self.assertEqual(develop((0,0,1,0),population,(2,4),1), 0.)


@unittest.skipUnless((RUNTIME/'librustmage.so').is_file(), 'requires schema-227 runtime')
class TacticalIntegrationTests(unittest.TestCase):
    def test_reproducible_non_overwriting_corpus(self):
        with TemporaryDirectory() as directory:
            results = [generate_dataset(RUNTIME,Path(directory)/name,family='combat',count=3,
                                        seed=87,horizon='current_combat') for name in ('a','b')]
            self.assertEqual(results[0]['records_sha256'],results[1]['records_sha256'])
            with self.assertRaises(FileExistsError):
                generate_dataset(RUNTIME,Path(directory)/'a',count=1)
            records = [json.loads(s) for s in (Path(directory)/'a/puzzles.jsonl').read_text().splitlines()]
            self.assertEqual(len({r['parent_id'] for r in records}),3)
            self.assertTrue(all(r['solution']['labels'] for r in records))
            from patchwork_automaton.replay.tactical_setup import Setup
            row = records[0]
            setup = Setup.from_dict(row['setup'])
            with replay_setup(RUNTIME, setup) as (_, raw):
                wrong_split = 'test' if row['partition'] == 'training' else 'training'
                with self.assertRaisesRegex(ValueError, 'held-out partition'):
                    RecordValidator().check(dict(row, partition=wrong_split), setup, raw, row['solution'])
                with self.assertRaisesRegex(ValueError, 'pair classification'):
                    RecordValidator().check(dict(row, pair_kind='flip'), setup, raw, row['solution'])

    def test_payoff_before_land_and_land_before_payoff(self):
        outcomes=[]
        for seed in (0,3):
            setup=generate_planning(RUNTIME,seed,'landfall')
            with replay_setup(RUNTIME,setup) as (g,r):
                result=solve_planning(g,r,'landfall')
            outcomes.append(result['categories'])
        self.assertEqual(outcomes,[['PlayLand'],['AnnounceCast']])

    def test_wait_for_opponent_and_immediate_offensive_pump(self):
        seen=set()
        for i in range(12):
            setup=generate_spell_setup(RUNTIME,i,'timing')
            with replay_setup(RUNTIME,setup) as (game,raw):
                result=solve_spell(game,raw)
            if result['status']=='verified':
                seen.add((setup.tags['tactic'],tuple(result['categories'])))
        self.assertIn(('wait_for_opponent',('Pass',)),seen)
        self.assertIn(('offensive_pump',('AnnounceCast',)),seen)

    def test_mulligan_uses_own_deck_counts_only(self):
        setup=generate_opening(RUNTIME,123,'mulligan')
        with replay_setup(RUNTIME,setup) as (game,raw):
            first=solve_opening(game,raw,'mulligan',setup=setup)
            reordered=deepcopy(setup)
            reordered.decks=[list(reversed(deck)) for deck in reordered.decks]
            second=solve_opening(game,raw,'mulligan',setup=reordered)
        self.assertEqual(first,second)
        self.assertIn(first['categories'][0], ('Keep','Mulligan'))

    def test_scry_for_a_native_legal_blocker(self):
        for seed,expected in ((6,'Top'),(9,'Bottom')):
            setup=generate_selection(RUNTIME,seed,'playing_to_outs')
            with replay_setup(RUNTIME,setup) as (game,raw):
                result=solve_selection(game,raw,'playing_to_outs',runtime=RUNTIME,setup=setup)
                self.assertEqual(result['denominator'],raw['players'][int(raw['actor'][1])]['library_count']-1)
            self.assertEqual(result['categories'],[expected])
