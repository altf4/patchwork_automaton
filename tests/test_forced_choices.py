"""Forced advancement must preserve policy inputs, outcomes, and guard limits."""
import ctypes as C
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from patchwork_automaton.neural.direct_standard import ForcedBatch, library, library_path
from patchwork_automaton.neural.standard_features import StandardEncoder
from patchwork_automaton.rl.standard_direct import play
import test_standard_direct_playback as reference_tests


@unittest.skipUnless(library_path().is_file(), 'Requires the direct Standard library')
class ForcedChoicesTests(unittest.TestCase):
    def compare(self, *, neural=False, **limits):
        game = dict(index=0, seed=1622610310010, decks=['mono-green-landfall', 'izzet-prowess'],
                    starting_player='P1')
        options = dict(game_timeout=120)
        options.update(limits)
        if neural:
            options.update(model=SimpleNamespace(feature_spec=StandardEncoder.feature_spec, memory_size=4),
                           batcher=reference_tests.FixedInference(), learner_seat=0, record_ppo=True)
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for mode in (False, True):
                output = Path(tmp) / str(mode)
                output.mkdir()
                rows.append(play(game, output=output, skip_forced_choices=mode, **options))
            a, b = rows
            self.assertNotEqual(a['status'], 'error', a.get('error'))
            self.assertNotEqual(b['status'], 'error', b.get('error'))
            for key in ('status', 'reason', 'winner_seat', 'turn', 'final_life', 'decisions', 'actions'):
                self.assertEqual(a.get(key), b.get(key), key)
            self.assertGreater(b['forced_choices_skipped'], 0)
            self.assertEqual(a['forced_choices_skipped'], 0)
            self.assertEqual(len(a['trajectories']), len(b['trajectories']))
            helper = reference_tests.MatchedPlaybackTests()
            for left, right in zip(a['trajectories'], b['trajectories']):
                self.assertEqual(left['samples'], right['samples'])
                helper.assert_samples_match(left, right, neural)

    def test_scripted_demonstrations_keep_intermediate_history(self):
        self.compare()

    def test_recurrent_policy_inputs_and_ppo_records_are_identical(self):
        self.compare(neural=True)

    def test_decision_limit_still_counts_every_forced_action(self):
        self.compare(neural=True, max_decisions=30)

    def test_turn_limit_stops_before_another_turn_is_played(self):
        self.compare(neural=True, max_turns=2)

    def test_external_watchdog_can_disable_the_inner_wall_clock_limit(self):
        self.compare(neural=True, game_timeout=float('inf'))

    def test_custom_policy_callbacks_are_preserved(self):
        from patchwork_automaton.baselines.standard import StandardAggro
        calls = []
        class Observer(StandardAggro):
            def observe(self, obs):
                calls.append(obs)
        row = play(dict(index=0, seed=22, decks=['mono-green-landfall'] * 2,
                        starting_player='P0'), max_decisions=30, opponent_policy_factory=Observer,
                   skip_forced_choices=True)
        self.assertFalse(row['forced_choices_enabled'])
        self.assertEqual(row['forced_choices_skipped'], 0)
        self.assertEqual(len(calls), 2 * (row['decisions'] + 1))

    def test_invalid_native_limits_reject_before_mutation(self):
        import json
        from patchwork_automaton.baselines.standard_decks import standard_deck
        from patchwork_automaton.neural.direct_standard import Metadata
        lib = library()
        cards = [card.name for card in standard_deck('mono-green-landfall').cards for _ in range(card.quantity)]
        session = lib.ds_new(json.dumps(dict(decks=[cards, cards], seed=22,
            starting_player='P0', deck_rules='Constructed')).encode())
        try:
            view = lib.ds_observe(session, 0)
            before = Metadata()
            try:
                self.assertTrue(lib.ds_metadata(view, C.byref(before)))
            finally:
                lib.ds_view_free(view)
            batch = ForcedBatch()
            self.assertFalse(lib.ds_advance_forced(session, 33, 50, 0, 60., C.byref(batch)))
            self.assertFalse(lib.ds_advance_forced(session, 32, 50, 4, 60., C.byref(batch)))
            view = lib.ds_observe(session, 0)
            try:
                metadata = Metadata()
                self.assertTrue(lib.ds_metadata(view, C.byref(metadata)))
                self.assertEqual(metadata.revision, before.revision)
            finally:
                lib.ds_view_free(view)
        finally:
            lib.ds_free(session)


if __name__ == '__main__':
    unittest.main()
