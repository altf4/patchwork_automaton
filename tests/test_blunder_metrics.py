import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from examples.score_blunders import InvalidRecording, game_evidence, scheduled_recordings, write_report
from patchwork_automaton.replay.blunder_metrics import summarize_blunders


def evidence(*events):
    return dict(version=1, events=[dict(seat=seat, kind=kind) for seat, kind in events])


class StubTracker:
    def __init__(self):
        self.calls = []

    def observe(self, raw, *, source, actions, seq):
        self.calls.append((raw['viewer'], source, seq))

    def result(self):
        return evidence(('P1', 'counter_own_spell'))


class BlunderMetricTests(unittest.TestCase):
    def test_distinct_roles_table_denominator_and_coverage(self):
        rows = [
            dict(index=4, status='draw', learner_seat=1, blunders=evidence()),
            dict(index=3, status='win', learner_seat=1, blunders=evidence(
                ('P1', 'counter_own_spell'), ('P1', 'counter_own_spell'), ('P0', 'empty_sweeper'))),
            dict(index=2, status='draw', learner_seat=0, adjudicated=True, blunders=evidence(('P1', 'empty_sweeper'))),
            dict(index=1, status='loss', learner_seat=0),
            dict(index=0, status='cutoff', learner_seat=1),
        ]
        r = summarize_blunders(rows)
        self.assertEqual(r['coverage'], dict(scheduled_games=5, scored_games=2, incomplete_games=2, unavailable_games=1))
        self.assertEqual(r['learner']['by_kind'], {'counter_own_spell': 2})
        self.assertEqual(r['learner']['blunders_per_game'], 1)
        self.assertEqual(r['opponent']['blunders_per_game'], .5)
        self.assertEqual(r['table']['blunders_per_game'], 1.5)
        self.assertEqual(r['table']['zero_blunder_games'], 1)
        self.assertIsNone(summarize_blunders(rows[-2:])['table']['blunders_per_game'])
        with tempfile.TemporaryDirectory() as directory:
            written = write_report(rows, Path(directory))
            data = (Path(directory) / 'games.jsonl').read_bytes()
            self.assertEqual(written['games_sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual([json.loads(line)['index'] for line in data.splitlines()], list(range(5)))

    def test_invalid_seats_or_uninstrumented_rows_are_unavailable(self):
        evidence_cases = [None, {}, evidence(('wrong', 'counter')), dict(version=4, events=[])]
        rows = [dict(status='win', learner_seat=1, blunders=obj) for obj in evidence_cases]
        rows.append(dict(status='loss', blunders=evidence()))
        summary = summarize_blunders(rows)
        self.assertEqual(summary['coverage']['unavailable_games'], len(rows))
        self.assertIsNone(summary['learner']['blunders_per_game'])

    def test_mixed_rule_versions_require_separate_denominators(self):
        rows = [dict(status='draw', learner_seat=0, blunders=dict(version=v, events=[])) for v in (1, 2)]
        with self.assertRaisesRegex(ValueError, 'different blunder rules'):
            summarize_blunders(rows)
        self.assertEqual(summarize_blunders(rows[1:])['version'], 2)

    def test_cast_coverage_by_seat_with_missing_legacy_counters(self):
        measured = dict(P0=dict(policy_casts=8, supported_casts=2), P1=dict(policy_casts=4, supported_casts=3))
        measured_zero = {seat: dict(policy_casts=0, supported_casts=0) for seat in ('P0', 'P1')}
        old = dict(status='win', learner_seat=0, blunders=evidence())
        new = dict(status='win', learner_seat=1, blunders=dict(evidence(), cast_coverage=measured))
        empty = dict(status='draw', learner_seat=0, blunders=dict(evidence(), cast_coverage=measured_zero))
        r = summarize_blunders([old, new, empty, dict(new, adjudicated=True)])
        self.assertEqual(r['table']['cast_coverage'], dict(games=2, unavailable_games=1, policy_casts=12,
                         supported_casts=5, supported_fraction=5/12))
        self.assertEqual(r['learner']['cast_coverage']['supported_casts'], 3)
        self.assertEqual(r['opponent']['cast_coverage']['supported_casts'], 2)
        self.assertIsNone(summarize_blunders([old])['table']['cast_coverage']['policy_casts'])
        self.assertEqual(summarize_blunders([empty])['table']['cast_coverage']['policy_casts'], 0)

    def test_capture_uses_acting_seat_order_and_requires_full_game(self):
        identity = dict(index=3, seed=77, learner_seat=1)
        raw = dict(viewer='P1', actor='P1', objects=[], actions=[], outcome=None)
        endpoint = dict(viewer='P0', actor=None, objects=[], actions=[], outcome={'Winner': 'P1'})
        rows = [
            dict(type='header', schema='control-game-v1', game=identity),
            dict(type='frame', seq=0, source='policy', actor='P1', p1=raw, actions=[dict(kind='Pass')]),
            dict(type='frame', seq=1, source='endpoint', actor=None, p0=endpoint, actions=[]),
            dict(type='result', result=dict(identity, status='loss')),
        ]
        def stream(data):
            return io.BytesIO(b'\n'.join(json.dumps(row).encode() for row in data))
        tracker = StubTracker()
        scored = game_evidence(stream(rows), identity, tracker)
        self.assertEqual(tracker.calls, [('P1', 'policy', 0), ('P0', 'endpoint', 1)])
        self.assertEqual(summarize_blunders([scored])['learner']['total'], 1)
        with self.assertRaisesRegex(InvalidRecording, 'terminal'):
            game_evidence(stream([*rows[:2], rows[-1]]), identity, StubTracker())
        with self.assertRaisesRegex(InvalidRecording, 'out-of-order'):
            game_evidence(stream([rows[0], rows[2]]), identity, StubTracker())
        with self.assertRaisesRegex(InvalidRecording, 'header'):
            game_evidence(stream([{'type': 'game'}]), identity, StubTracker())

    def test_missing_scheduled_files_stay_in_denominator_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'games').mkdir()
            (root / 'schedule.json').write_text(json.dumps([dict(index=2), dict(index=1)]))
            (root / 'games/game-000002.jsonl.gz').touch()
            jobs = list(scheduled_recordings(root))
            self.assertEqual([s['index'] for _, s in jobs], [1, 2])
            self.assertFalse(jobs[0][0].is_file())
