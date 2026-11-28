"""Combo package proofs, full-deck splits and the normal tactical entry points."""
from collections import Counter
import os
from pathlib import Path
import random
import unittest

from patchwork_automaton.replay.tactical_combo import FAMILIES, certified, generate_combo, pilot_build
from patchwork_automaton.replay.tactical_combo_decks import (
    MECHANISMS, SHELLS, build, combo_groups, combo_partition, opponent, packages,
)
from patchwork_automaton.replay.tactical_dataset import (
    build_setup, describe_position, flip_evidence, grade, pin_card_pool, position_partition,
)
from patchwork_automaton.replay.tactical_holdout import card_holdout
from patchwork_automaton.replay.tactical_setup import BASIC_LANDS, replay_setup


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class DeckTests(unittest.TestCase):
    def test_whole_packages_and_strategic_builds(self):
        rng = random.Random(12)
        pool = packages()
        self.assertGreater(len(pool), 100)
        self.assertEqual({p.mechanism for p in pool}, set(MECHANISMS))
        self.assertEqual(len({p.key for p in pool}), len(pool))
        distinct = set()
        for mechanism in MECHANISMS:
            pkg = next(p for p in pool if p.mechanism == mechanism)
            for style in SHELLS:
                for number in range(3):
                    deck = build(pkg, style, number).deck
                    self.assertEqual(len(deck), 60)
                    counts = Counter(deck)
                    self.assertTrue(all(counts[n] >= 2 for n in pkg.names))
                    self.assertTrue(all(n in BASIC_LANDS or copies <= 4 for n, copies in counts.items()))
                    other = opponent(rng)[0]
                    meta = combo_groups([deck, other], 0, pkg)
                    self.assertEqual(meta, combo_groups([other[::-1], deck[::-1]], 1, pkg))
                    new = combo_groups([deck, opponent(rng)[0]], 0, pkg)
                    self.assertEqual(combo_partition(meta, None), combo_partition(new, None))
                    distinct.add(meta['deck'])
        self.assertEqual(len(distinct), len(MECHANISMS) * len(SHELLS) * 3)

    def test_whole_package_reservations_and_optional_card_constraints(self):
        rng = random.Random(4)
        enemy = opponent(rng)[0]
        train, val, test = (next((p, b, m) for p in packages() for b in (build(p, 'pressure', k) for k in range(6))
                                 for m in [combo_groups([b.deck, enemy], 0, p)]
                                 if combo_partition(m, None)[0] == part)
                            for part in ('training', 'validation', 'test'))
        self.assertNotEqual(train[0], test[0])
        self.assertEqual(combo_partition(val[2], None)[1], 'combo_build')
        for style in SHELLS:
            self.assertEqual(combo_partition(combo_groups([build(test[0], style, 6).deck, enemy], 0, test[0]), None),
                             ('test', 'combo_package'))
        holdout = card_holdout(31)
        reserved = next(n for n, part in holdout.by_name.items() if part == 'test')
        self.assertEqual(combo_partition(dict(train[2], roles=[reserved]), holdout), (None, None))
        polluted = list(enemy)
        polluted[0] = train[0].engine
        with self.assertRaises(ValueError):
            combo_groups([test[1].deck, polluted], 0, test[0])


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Requires the pinned RustMage runtime')
class NativeComboTests(unittest.TestCase):
    def test_independent_seeds_reproduce_the_matchup_across_game_starts(self):
        pilot = pilot_build(random.Random(1), 1)[1].deck
        enemy = opponent(random.Random(4))[0]
        starts = set()
        from patchwork_automaton.replay.tactical_setup import SetupRejected
        for seed in range(24):
            try:
                setup = generate_combo(RUNTIME, seed, 'combo_assembly', deck_seed=1, opponent_seed=4)
            except SetupRejected:
                continue
            side = setup.tags['pilot']
            self.assertEqual(Counter(setup.decks[side]), Counter(pilot))
            self.assertEqual(Counter(setup.decks[1-side]), Counter(enemy))
            starts.add(setup.engine_seed)
            if len(starts) == 2:
                break
        self.assertEqual(len(starts), 2)

    def test_joint_payoff_for_each_mechanism(self):
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                candidates = [p for p in packages() if p.mechanism == mechanism]
                self.assertTrue(any(certified(RUNTIME, pkg) for pkg in candidates))

    def test_all_seven_routines_have_replayable_informative_roots(self):
        seeds = (2, 1, 1, 0, 1, 1, 2)
        for family, seed in zip(FAMILIES, seeds, strict=True):
            with self.subTest(family=family):
                setup = build_setup(RUNTIME, seed, family, None, 'base')
                pin_card_pool(setup, RUNTIME)
                with replay_setup(RUNTIME, setup) as (game, raw):
                    meta = describe_position(raw, setup)
                    self.assertIn(position_partition(meta)[0], ('training', 'validation', 'test'))
                    result = grade(family, game, raw, max_nodes=6000, horizon='return_attack', setup=setup, runtime=RUNTIME)
                    self.assertEqual(result['status'], 'verified', result)
                    self.assertEqual(result['labels'][0]['prefix'], [])
                    self.assertLess(len(result['accepted_actions']), len(result['offered_actions']))
                    if family == 'combo_execution':
                        self.assertEqual(result['score'][0], 1)
                    if family == 'combo_assembly':
                        self.assertEqual(raw['decision'], 'library_selection')
                    if family == 'combo_interaction':
                        self.assertTrue(raw['stack'])

    def test_same_list_same_board_opposite_commitment(self):
        roots, results, decks = [], [], []
        for variant in ('base', 'pressure'):
            setup = build_setup(RUNTIME, 17642239204372493050, 'combo_threshold', None, variant)
            pin_card_pool(setup, RUNTIME)
            with replay_setup(RUNTIME, setup) as (game, raw):
                roots.append(raw)
                decks.append(setup.decks)
                results.append(grade('combo_threshold', game, raw, max_nodes=6000, horizon='return_attack',
                                     setup=setup, runtime=RUNTIME))
        self.assertEqual(*decks)
        self.assertTrue(flip_evidence(*roots, *results))
        self.assertIn('lethal', results[0]['categories'])
        self.assertIn('short_of_lethal', results[1]['categories'])
