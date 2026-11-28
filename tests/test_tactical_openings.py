from fractions import Fraction
from math import comb
import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_openings import (
    BODIES, develop, opening_scores, redraw_value, samples, solve_opening, standard_opening_bodies,
)
from patchwork_automaton.replay.tactical_setup import Setup, apply_action, open_game, opening_decks, replay_setup

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class OpeningTests(unittest.TestCase):
    @unittest.skipUnless((RUNTIME / 'librustmage.so').exists(), 'requires the pinned Direct runtime')
    def test_one_matching_source_pays_every_declared_turn_two_body(self):
        rows = standard_opening_bodies()
        self.assertGreater(sum(len(cards) for _, cards in rows), 200)
        for color, pool in rows:
            off_color = next(other for other in BODIES if other != color)
            for name, cost in pool:
                decks = opening_decks(RUNTIME, 71, 'P0', [[name, color], []], [off_color, off_color])
                setup = Setup(71, 'P0', decks, [], {})
                with self.subTest(name=name), open_game(RUNTIME, setup) as (game, raw):
                    for _ in range(160):
                        actions = raw['actions']
                        objects = {o['id']: o for o in raw['objects']}
                        if raw['actor'] == raw['active'] == 'P0' and raw['step'] == 'Main1':
                            lands = [a for a in actions if a['kind'] == 'PlayLand']
                            if lands:
                                action = max(lands, key=lambda a: objects[a['card']]['name'] == color)
                                raw = apply_action(game, raw, action)
                                continue
                            count = sum(o['controller'] == 'P0' and o['zone'] == 'Battlefield'
                                        for o in objects.values())
                            if count:
                                self.assertEqual(any(a['kind'] == 'AnnounceCast' for a in actions), count >= cost)
                                if count == 2:
                                    break
                        action = next(a for a in actions if a['kind'] in (
                            'Keep', 'FinishOpeningHand', 'Pass', 'FinishAttackers', 'FinishBlockers', 'Discard'))
                        raw = apply_action(game, raw, action)
                    else:
                        self.fail('Did not reach second native land drop')

    def test_posterior_keep_weights_every_compatible_shell_by_observed_hand(self):
        # Five Bears and two Mountains identify both colors, one creature,
        # and no red creature. A Forest casts a Bear. Either of the two early
        # red bodies can also be cast immediately if it is the one draw.
        weighted_hits = mass = 0
        for lands in (19, 22, 25, 27):
            for delta in range(-3, 4):
                for split in range(-4, 5):
                    a, b = lands // 2 + delta, (60 - lands) // 2 + split
                    for forests, bears in ((a, b), (lands - a, 60 - lands - b)):
                        mountains = lands - forests
                        red = 60 - lands - bears
                        likelihood = comb(mountains, 2) * comb(bears, 5)
                        weighted_hits += likelihood * (3 * forests + 2 * red)
                        mass += 3 * likelihood
        hand = tuple(sorted(['Grizzly Bears'] * 5 + ['Mountain'] * 2))
        self.assertEqual(opening_scores(hand, 1, 'mulligan')['Keep'],
                         (Fraction(weighted_hits, 53 * mass), 7))

    def test_different_numbers_of_hidden_card_names_do_not_reweight_colors(self):
        hand = ('Mountain',) * 7
        pool = (('Forest', (('F1', 1),)), ('Mountain', (('M1', 2), ('M2', 4))),
                ('Island', (('I1', 1), ('I2', 4))))
        # Eight interchangeable green creatures have the same development
        # distribution as one. The probability of choosing Forest stays fixed.
        larger = (('Forest', tuple((f'F{i}', 1) for i in range(8))), *pool[1:])
        self.assertEqual(opening_scores(hand, 2, 'mulligan', pool),
                         opening_scores(hand, 2, 'mulligan', larger))

    def test_redraw_shortcut_matches_every_bottom_and_draw(self):
        counts = (4, 3, 3, 2)
        for costs in ((1, 2), (2, 4), (2, 2)):
            for draws in (1, 2):
                cases, total = samples(counts, 7)
                expected = 0
                for hand, weight in cases:
                    unseen = tuple(c - h for c, h in zip(counts, hand))
                    futures, future_count = samples(unseen, draws)
                    scores = []
                    for j, n in enumerate(hand):
                        if n:
                            successes = 0
                            for future, ways in futures:
                                h = [held + draw - (j == i) for i, (held, draw) in enumerate(zip(hand, future))]
                                if any(h[i] and h[i + 2] and sum(h[:2]) >= cost and cost <= 2
                                       for i, cost in enumerate(costs)):
                                    successes += ways
                            scores.append(successes)
                    expected += weight * max(scores)
                self.assertAlmostEqual(redraw_value(counts, costs, draws), expected / (total * future_count))

    @unittest.skipUnless((RUNTIME / 'librustmage.so').exists(), 'requires the pinned Direct runtime')
    def test_identical_acting_views_get_identical_grades_for_opposite_full_deck_optima(self):
        seed = 123
        names = ('Forest', 'Mountain', 'Grizzly Bears', 'Goblin Piker')
        hand = (0, 2, 5, 0)
        ordered = [name for name, n in zip(names, hand) for _ in range(n)]
        decks = opening_decks(RUNTIME, seed, 'P0', [(), ordered], ['Island', 'Mountain'], size=60)
        start = Setup(seed, 'P0', decks, [], {})
        with open_game(RUNTIME, start) as (game, _):
            slots = {o['id'] - 60 for o in game.observe('P1')['objects']
                     if o['zone'] == 'Hand' and o['owner'] == 'P1'}
        views, results, full_deck_choices = [], [], []
        for counts in ((10, 9, 16, 25), (16, 11, 13, 20)):
            unseen = tuple(n - h for n, h in zip(counts, hand))
            keep = develop(hand, unseen, (2, 2), 2)
            full_deck_choices.append(keep >= redraw_value(counts, (2, 2), 2))
            remaining = iter(name for name, n in zip(names, unseen) for _ in range(n))
            deck = [card if i in slots else next(remaining) for i, card in enumerate(decks[1])]
            setup = Setup(seed, 'P0', [decks[0], deck], [dict(kind='Keep')], {})
            with replay_setup(RUNTIME, setup) as (game, raw):
                views.append(raw)
                results.append(solve_opening(game, raw, 'mulligan'))
        self.assertEqual(full_deck_choices, [True, False])
        self.assertEqual(views[0], views[1])
        self.assertEqual(results[0], results[1])
