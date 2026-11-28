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
from patchwork_automaton.replay.tactical_selection import _resolve_draw, generate_selection, solve_selection
from patchwork_automaton.replay.tactical_spells import _moves, _Ungraded, generate_spell_setup, menu_version, solve_spell
from patchwork_automaton.replay.tactical_setup import apply_action, replay_setup

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class SamplingTests(unittest.TestCase):
    def test_native_land_drops_and_priority_mana_side_effects(self):
        passed = {'kind': 'Pass'}
        land = {'kind': 'PlayLand', 'card': 2}
        tap = {'kind': 'TapMana', 'card': 1}
        basic = {'zone': 'Battlefield', 'id': 1, 'name': 'Forest', 'kinds': 2}
        view = dict(decision='priority', actions=[passed, land, tap], objects=[basic])
        self.assertEqual(_moves(view), [passed, land])
        with menu_version(1):
            self.assertEqual(_moves(view), [passed])
        # Starting Town can buy colored mana for a life. That activation
        # changes the winner in a one-life puzzle even without casting a spell.
        costly = dict(view, objects=[dict(basic, name='Starting Town')],
                      actions=[passed, dict(kind='AnnounceMana', card=1)])
        with self.assertRaisesRegex(_Ungraded, 'unverified cost or effect'):
            _moves(costly)
        # An ability targeting tapped creatures cannot distinguish a tapped
        # Forest. It can distinguish a tapped mana creature.
        walker = {'zone': 'Battlefield', 'id': 3, 'name': 'Ajani, Outland Chaperone', 'kinds': 64}
        self.assertEqual(_moves(dict(view, objects=[basic, walker])), [passed, land])
        elf = dict(basic, name='Llanowar Elves', kinds=1)
        with self.assertRaisesRegex(_Ungraded, 'tapping'):
            _moves(dict(view, objects=[elf, walker]))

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
        for seed in (0,5):
            setup=generate_planning(RUNTIME,seed,'landfall')
            with replay_setup(RUNTIME,setup) as (g,r):
                result=solve_planning(g,r,'landfall')
            outcomes.append(result['categories'])
        self.assertEqual(outcomes,[['PlayLand'],['AnnounceCast']])

    def test_wait_for_opponent_and_immediate_offensive_pump(self):
        cases = ((5, 'wait_for_opponent', 'Pass'), (0, 'offensive_pump', 'AnnounceCast'),
                 (9, 'before_attack', 'AnnounceActivate'))
        for seed, tactic, expected in cases:
            with self.subTest(tactic=tactic):
                setup = generate_spell_setup(RUNTIME, seed, 'timing')
                with replay_setup(RUNTIME, setup) as (game, raw):
                    result = solve_spell(game, raw)
                self.assertEqual(setup.tags['tactic'], tactic)
                self.assertEqual(result['status'], 'verified')
                self.assertEqual(result['categories'], [expected])

    def test_standard_mulligan_is_independent_of_hidden_card_order(self):
        setup=generate_opening(RUNTIME,1,'mulligan')
        with replay_setup(RUNTIME,setup) as (game,raw):
            first=solve_opening(game,raw,'mulligan',setup=setup)
            reordered=deepcopy(setup)
            reordered.decks=[list(reversed(deck)) for deck in reordered.decks]
            second=solve_opening(game,raw,'mulligan',setup=reordered)
        self.assertEqual(first,second)
        self.assertIn(first['categories'][0], ('Keep','Mulligan'))

    def test_scry_for_a_native_legal_blocker(self):
        for seed,expected,window in ((4,'Top','End'),(41,'Bottom','End'),(2,'Graveyard','Main1')):
            setup=generate_selection(RUNTIME,seed,'playing_to_outs')
            with replay_setup(RUNTIME,setup) as (game,raw):
                result=solve_selection(game,raw,'playing_to_outs',runtime=RUNTIME,setup=setup)
                self.assertEqual(result['denominator'],raw['players'][int(raw['actor'][1])]['library_count']-1)
                self.assertEqual(raw['step'], window)
                top = next(a for a in raw['actions'] if a.get('destination') == 'Top')
                with game.clone() as branch:
                    after, card = _resolve_draw(branch, raw, top, apply_action)
                self.assertEqual(after['turn'], raw['turn'] + int(window == 'End'))
                self.assertEqual(after['active'], raw['actor'])
                self.assertEqual(after['step'], 'Main1')
                self.assertEqual(card['name'], raw['library_choice']['remaining'][0]['name'])
            self.assertEqual(result['categories'],[expected])
