"""Protocol contracts for fixed roots, independent banks and visible selection.

These tests use synthetic deck identifiers and action descriptions; they run no
engine games, inference, or optimizer updates.
"""
from collections import Counter
import unittest

import collect


DECKS = [f"deck-{index}" for index in range(10)]


class RootScheduleTests(unittest.TestCase):
    def test_both_partitions_cover_every_ordered_matchup_once(self):
        rows = collect.schedule(DECKS, "collect")
        self.assertEqual(len(rows), 200)
        self.assertEqual([row["index"] for row in rows], list(range(200)))
        self.assertEqual(len({row["root_id"] for row in rows}), 200)
        expected = Counter((a, b) for a in DECKS for b in DECKS)
        for rep, partition in enumerate(("training", "validation")):
            selected = [row for row in rows if row["partition"] == partition]
            self.assertEqual(len(selected), 100)
            self.assertEqual({row["rep"] for row in selected}, {rep})
            self.assertEqual(Counter((row["learner_deck"], row["opponent_deck"])
                                     for row in selected), expected)
            self.assertEqual(Counter((row["learner_seat"], row["starting_player"])
                                     for row in selected),
                             Counter({(0, "P0"): 25, (0, "P1"): 25,
                                      (1, "P0"): 25, (1, "P1"): 25}))

    def test_focal_deck_tracks_the_declared_seat(self):
        for row in collect.schedule(DECKS, "collect"):
            self.assertEqual(row["decks"][row["learner_seat"]], row["learner_deck"])
            self.assertEqual(row["decks"][1-row["learner_seat"]], row["opponent_deck"])
            self.assertEqual(DECKS[row["deck_index"]], row["learner_deck"])

    def test_registered_seed_endpoints_and_unique_root_streams(self):
        rows = collect.schedule(DECKS, "collect")
        self.assertEqual(rows[0]["seed"], 802611060000)
        self.assertEqual(rows[-1]["seed"], 802611060199)
        self.assertEqual(rows[0]["policy_seeds"], [832611060000, 832611060001])
        streams = [row["seed"] for row in rows]
        streams.extend(seed for row in rows for seed in row["policy_seeds"])
        self.assertEqual(len(streams), len(set(streams)))

    def test_acceptance_has_separate_seeds_and_one_root_per_focal_deck(self):
        acceptance = collect.schedule(DECKS, "acceptance")
        production = collect.schedule(DECKS, "collect")
        self.assertEqual(len(acceptance), 10)
        self.assertEqual(Counter(row["learner_deck"] for row in acceptance), Counter(DECKS))
        self.assertEqual({row["partition"] for row in acceptance}, {"acceptance"})
        self.assertEqual(acceptance[0]["seed"], 812611060000)
        self.assertEqual(acceptance[0]["policy_seeds"], [862611060000, 862611060001])
        def streams(rows):
            return {row["seed"] for row in rows} | {
                seed for row in rows for seed in row["policy_seeds"]}
        self.assertFalse(streams(acceptance) & streams(production))

    def test_invalid_deck_inventory_cannot_silently_change_the_protocol(self):
        for decks in (DECKS[:9], DECKS + ["extra"], ["same"] * 10):
            with self.subTest(decks=decks), self.assertRaises(ValueError):
                collect.schedule(decks, "collect")


class ContinuationSeedTests(unittest.TestCase):
    def test_banks_roots_replicates_seats_and_phases_have_disjoint_streams(self):
        streams = []
        for phase, roots, repetitions in (("collect", 200, 16), ("acceptance", 10, 2)):
            for root in range(roots):
                for bank in ("discovery", "validation"):
                    for replicate in range(repetitions):
                        for seat in (0, 1):
                            streams.append(collect.continuation_seed(
                                phase, root, bank, replicate, seat))
        self.assertEqual(len(streams), 12880)
        self.assertEqual(len(streams), len(set(streams)))
        root_streams = {
            seed
            for phase in ("collect", "acceptance")
            for row in collect.schedule(DECKS, phase)
            for seed in [row["seed"], *row["policy_seeds"]]
        }
        self.assertFalse(root_streams & set(streams))

    def test_fixed_common_random_numbers_are_reproducible(self):
        # Action is deliberately absent from this key: alternative actions at
        # one root share each replica's policy-randomness stream, not its result.
        first = collect.continuation_seed("collect", 42, "validation", 15, 1)
        self.assertEqual(first, 822611481151)
        self.assertEqual(first, collect.continuation_seed("collect", 42, "validation", 15, 1))
        self.assertNotEqual(first, collect.continuation_seed("collect", 42, "discovery", 15, 1))

    def test_out_of_range_keys_cannot_alias_another_valid_stream(self):
        invalid = [
            ("unknown", 0, "discovery", 0, 0),
            ("collect", -1, "discovery", 0, 0),
            ("collect", 200, "discovery", 0, 0),
            ("acceptance", 10, "discovery", 0, 0),
            ("collect", 0, "unknown", 0, 0),
            ("collect", 0, "discovery", -1, 0),
            ("collect", 0, "discovery", 16, 0),
            ("acceptance", 0, "discovery", 2, 0),
            ("collect", 0, "discovery", 0, -1),
            ("collect", 0, "discovery", 0, 2),
        ]
        for key in invalid:
            with self.subTest(key=key), self.assertRaises(ValueError):
                collect.continuation_seed(*key)


class VisibleRootSelectionTests(unittest.TestCase):
    def test_every_declared_strategic_kind_is_eligible(self):
        expected = {"AnnounceCast", "BeginCast", "Cast", "AnnounceActivate",
                    "BeginActivate", "Activate", "Attack", "Block"}
        self.assertEqual(set(collect.STRATEGIC_KINDS), expected)
        for kind in expected:
            with self.subTest(kind=kind):
                self.assertTrue(collect.eligible_root(
                    5, 0, 0, [{"kind": "Pass"}, {"kind": kind}]))

    def test_complete_action_slate_is_bounded_without_truncation(self):
        actions = [{"kind": "Attack"}] + [{"kind": "Pass"}] * 4
        for count in range(1, 6):
            with self.subTest(count=count):
                self.assertEqual(collect.eligible_root(5, 0, 0, actions[:count]),
                                 2 <= count <= 4)

    def test_pregame_opponent_and_nonstrategic_roots_are_excluded(self):
        actions = [{"kind": "Pass"}, {"kind": "Block"}]
        self.assertFalse(collect.eligible_root(4, 0, 0, actions))
        self.assertFalse(collect.eligible_root(5, 1, 0, actions))
        self.assertFalse(collect.eligible_root(
            5, 0, 0, [{"kind": "Pass"}, {"kind": "PlayLand"}]))

    def test_nonselection_fields_cannot_change_eligibility(self):
        actions = [{"kind": "Pass"}, {"kind": "Attack"}]
        enriched = [dict(action, outcome=-1, probability=0, q_value=1,
                         hidden_hand=["irrelevant"], proposed_target=None)
                    for action in actions]
        self.assertEqual(collect.eligible_root(5, 0, 0, actions),
                         collect.eligible_root(5, 0, 0, enriched))


if __name__ == "__main__":
    unittest.main()
