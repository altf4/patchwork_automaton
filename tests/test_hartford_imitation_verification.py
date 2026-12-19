"""Protocol/recording regressions for the isolated current-model IL check."""
from collections import Counter
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import pickle
import struct
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tempfile
import unittest

_path = Path(__file__).parents[1] / 'examples/verify_hartford_imitation.py'
_spec = importlib.util.spec_from_file_location('verify_hartford_imitation', _path)
verification = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verification)


@contextmanager
def pre_tensorflow_host(limits=None):
    """Model a fresh worker without changing pytest's imports or address-space limit."""
    import resource
    if limits is None:
        limits = (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
    with (
        patch.object(verification, 'sys', SimpleNamespace(modules={})),
        patch('resource.getrlimit', return_value=limits),
        patch('resource.setrlimit') as setter,
    ):
        yield setter


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.tmp_path = Path(self.directory.name)

    def test_full_teacher_schedule_balances_every_partition_and_stratum(self):
        rows = verification.schedule(722611060000)
        assert len(rows) == 2000
        assert len({r['seed'] for r in rows}) == 2000
        strata = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'],
            r['starting_player'], r['partition']) for r in rows)
        assert len(strata) == 800
        assert {v for k, v in strata.items() if k[-1] == 'training'} == {4}
        assert {v for k, v in strata.items() if k[-1] == 'validation'} == {1}
        assert sum(r['partition'] == 'training' for r in rows) == 1600
        for row in rows:
            assert row['decks'][row['learner_seat']] == row['learner_deck']
            assert row['decks'][1 - row['learner_seat']] == row['opponent_deck']


    def test_evaluation_is_disjoint_and_balanced_but_repeatable_for_pairing(self):
        rows = verification.schedule(732611060000, evaluation=True)
        assert len(rows) == 400
        assert len({(r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player']) for r in rows}) == 400
        assert rows == verification.schedule(732611060000, evaluation=True)
        assert not {r['seed'] for r in rows} & {r['seed'] for r in verification.schedule(722611060000)}
        assert {r['partition'] for r in rows} == {'evaluation'}


    def test_smoke_covers_every_deck_in_both_seats(self):
        rows = verification.schedule(742611060000, smoke=True)
        assert len(rows) == 20
        assert {(r['learner_deck'], r['learner_seat']) for r in rows} == {(d, s) for d in verification.DECKS for s in (0, 1)}
        assert Counter(r['partition'] for r in rows) == {'training': 16, 'validation': 4}
        assert len(verification.schedule(752611060000, smoke=True, evaluation=True)) == 40


    @staticmethod
    def record(action=1):
        from patchwork_automaton.neural.compact_identity import IdentityDecision
        empty = (np.array([0], np.int32), np.empty(0, np.uint16), np.empty(0, np.float32))
        return IdentityDecision(nodes=empty, local=empty, context=empty,
            roles=np.zeros((2, 3), np.int32), edges=np.empty((0, 3), np.int32),
            refs=np.empty((0, 3), np.int32), ref_values=np.empty(0, np.float32),
            board_nodes=0, action=action, deck=3, kind=7, dense_bytes=12,
            identity_ids=np.zeros(1, np.int32), identity_base_nodes=np.zeros(1, np.int32),
            identity_roles=np.zeros((2, 3), np.int32), identity_context=0)


    @staticmethod
    def frame(sample):
        payload = pickle.dumps(dict(record=sample, player=1, action_kind='Cast', decision_kind='priority'), protocol=5)
        return struct.pack('<Q', len(payload)) + payload


    def test_framed_records_preserve_complete_prefix_after_timeout(self):
        tmp_path = self.tmp_path
        path = tmp_path / 'records.bin'
        first = self.frame(self.record())
        path.write_bytes(first + self.frame(self.record())[:17])
        rows, valid, truncated = verification.read_frames(path)
        assert len(rows) == 1
        assert valid == len(first)
        assert truncated == 17
        assert rows[0]['record'].action == 1


    def test_frames_reject_illegal_teacher_label(self):
        tmp_path = self.tmp_path
        path = tmp_path / 'records.bin'
        path.write_bytes(self.frame(self.record(action=2)))
        with self.assertRaisesRegex(ValueError, 'teacher label'):
            verification.read_frames(path)


    def test_frames_reject_forged_unbounded_length(self):
        tmp_path = self.tmp_path
        path = tmp_path / 'records.bin'
        path.write_bytes(struct.pack('<Q', 2 ** 40))
        with self.assertRaisesRegex(ValueError, 'frame length'):
            verification.read_frames(path)


    def test_successful_teacher_record_is_reused_only_if_hash_matches(self):
        tmp_path = self.tmp_path
        expected = verification.schedule(742611060000, smoke=True)[0]
        path = tmp_path / 'records.bin'
        path.write_bytes(self.frame(self.record()))
        row = dict(expected, status='draw', records_path=str(path), records_sha256=verification.sha256(path),
            samples=1, valid_prefix_bytes=path.stat().st_size, truncated_tail_bytes=0)
        verification.validate_teacher_row(row, expected)
        path.write_bytes(self.frame(self.record(action=0)))
        with self.assertRaisesRegex(ValueError, 'changed'):
            verification.validate_teacher_row(row, expected)


    def test_failed_teacher_attempt_is_not_silently_accepted(self):
        tmp_path = self.tmp_path
        expected = verification.schedule(742611060000, smoke=True)[0]
        with self.assertRaisesRegex(RuntimeError, 'teacher failed'):
            verification.validate_teacher_row(dict(expected, status='error', error='teacher failed'), expected)


    def test_existing_artifacts_cannot_be_overwritten(self):
        tmp_path = self.tmp_path
        path = tmp_path / 'artifact.json'
        verification.write_once(path, {'value': 1})
        verification.write_once(path, {'value': 1})
        with self.assertRaisesRegex(ValueError, 'differs'):
            verification.write_once(path, {'value': 2})
        assert json.loads(path.read_text()) == {'value': 1}


    def test_metrics_separate_nonpass_decks_and_whole_games(self):
        result = verification.metrics(np.array([.1, 2., .3, 3.]), np.array([1., 0., 1., 0.]),
            np.array([0, 0, 1, 1]), np.array(['Pass', 'Cast', 'Pass', 'Cast']), np.array([0, 0, 1, 1]))
        assert result['overall']['accuracy'] == .5
        assert result['non_pass']['accuracy'] == 0.
        assert result['action_kinds']['Pass']['accuracy'] == 1.
        assert set(result['games']) == {'0', '1'}
        assert result['games']['0']['cross_entropy'] == 1.05


    def test_evaluation_focal_result_and_no_trajectory_rule(self):
        planned = verification.schedule(732611060000, evaluation=True)[0]
        row = dict(planned, status='win', trajectories=[], winner_seat=planned['learner_seat'], draw=False, learner_won=True)
        verification.validate_eval_row(row, planned)
        with self.assertRaisesRegex(ValueError, 'training trajectories'):
            verification.validate_eval_row(dict(row, trajectories=['record']), planned)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            verification.validate_eval_row(dict(row, learner_won=False), planned)


    def test_evaluation_rejects_missing_outcome_and_schedule_drift(self):
        planned = verification.schedule(732611060000, evaluation=True)[0]
        with self.assertRaisesRegex(RuntimeError, 'failed'):
            verification.validate_eval_row(dict(planned, status='error'), planned)
        with self.assertRaisesRegex(ValueError, 'schedule'):
            verification.validate_eval_row(dict(planned, seed=1), planned)

    def make_stream_dataset(self):
        from test_compact_identity import record as identity_record
        rows = verification.schedule(742611060000, smoke=True)
        partitions = {'training': [], 'validation': []}
        kinds, games = [], []
        for row in rows:
            samples = [replace(identity_record(lands=1 + row['index'] % 3),
                action=action, deck=verification.DECKS.index(row['decks'][1])) for action in (1, 0)]
            path = self.tmp_path / f'record-{row["index"]}.bin'
            path.write_bytes(b''.join(self.frame(sample) for sample in samples))
            partitions[row['partition']].extend(samples)
            if row['partition'] == 'validation':
                kinds.extend(['Cast'] * len(samples))
                games.extend([row['index']] * len(samples))
            row.update(status='draw', records_path=str(path), records_sha256=verification.sha256(path),
                samples=len(samples), valid_prefix_bytes=path.stat().st_size, truncated_tail_bytes=0,
                compact_bytes=sum(sample.nbytes for sample in samples), samples_by_seat={'1': len(samples)})
        (self.tmp_path / 'dataset.json').write_text(json.dumps({'games': rows}))
        return SimpleNamespace(output=self.tmp_path, seed=742611060000, smoke=True), partitions, kinds, games

    def test_streamed_input_arrays_are_bitwise_identical_to_original_whole_dataset_pack(self):
        from patchwork_automaton.neural.compact_identity import pack
        args, partitions, kinds, games = self.make_stream_dataset()
        expected = {name: pack(records) for name, records in partitions.items()}
        # The corrected path must not call the list-materializing frame reader.
        with (
            pre_tensorflow_host(),
            patch.object(verification, 'read_frames', side_effect=AssertionError('whole-game list reader called')),
        ):
            arrays, held, held_kinds, held_games, metadata = verification.prepare_teacher_arrays(args)
        for name, actual in [('training', arrays), ('validation', held)]:
            self.assertEqual(set(expected[name]), set(actual))
            for key in actual:
                self.assertEqual(actual[key].dtype, expected[name][key].dtype)
                np.testing.assert_array_equal(actual[key], expected[name][key])
            self.assertEqual(metadata['packed_array_hashes'][name], verification.packed_array_hashes(expected[name]))
        np.testing.assert_array_equal(held_kinds, kinds)
        np.testing.assert_array_equal(held_games, games)
        self.assertEqual(metadata['train_choices'], 32)
        self.assertEqual(metadata['holdout_choices'], 8)
        self.assertEqual(metadata['packed_bytes'], sum(v.nbytes for data in expected.values() for v in data.values()))

    def test_streaming_admission_keeps_combined_encoded_byte_cap(self):
        from patchwork_automaton.neural.compact_identity import pack
        args, partitions, _, _ = self.make_stream_dataset()
        exact_bytes = sum(v.nbytes for records in partitions.values() for v in pack(records).values())
        with pre_tensorflow_host(), self.assertRaises((ValueError, MemoryError)):
            verification.prepare_teacher_arrays(args, maximum_bytes=exact_bytes - 1)

    def test_stream_reader_enforces_original_prefix_and_metadata(self):
        args, _, _, _ = self.make_stream_dataset()
        row = json.loads((args.output / 'dataset.json').read_text())['games'][0]
        path = Path(row['records_path'])
        with path.open('ab') as stream:
            stream.write(struct.pack('<Q', 100) + b'partial')
        row.update(records_sha256=verification.sha256(path), truncated_tail_bytes=15, reason='wall_clock_timeout')
        self.assertEqual(len(list(verification.iter_teacher_records(row))), 2)
        row['samples'] += 1
        with self.assertRaisesRegex(ValueError, 'accounting'):
            list(verification.iter_teacher_records(row))

    def test_array_hashes_accept_empty_edge_arrays_and_detect_dtype_changes(self):
        first = verification.packed_array_hashes({'empty': np.empty((0, 3), np.int32)})
        second = verification.packed_array_hashes({'empty': np.empty((0, 3), np.int64)})
        self.assertNotEqual(first, second)

    def test_host_preparation_soft_limit_is_restored_on_success(self):
        import resource
        before = (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
        with pre_tensorflow_host(before) as setter:
            with verification.bounded_host_preparation() as admitted:
                self.assertEqual(admitted, 8 * 1024**3)
            self.assertEqual(setter.call_args_list[0].args, (resource.RLIMIT_AS, (8 * 1024**3, before[1])))
            self.assertEqual(setter.call_args_list[-1].args, (resource.RLIMIT_AS, before))

    def test_host_preparation_keeps_stricter_existing_limit_and_restores_after_failure(self):
        import resource
        before = (6 * 1024**3, 12 * 1024**3)
        with pre_tensorflow_host(before) as setter:
            with self.assertRaisesRegex(MemoryError, 'allocation'):
                with verification.bounded_host_preparation() as admitted:
                    self.assertEqual(admitted, before[0])
                    raise MemoryError('allocation')
            self.assertEqual(setter.call_args_list[0].args, (resource.RLIMIT_AS, before))
            self.assertEqual(setter.call_args_list[-1].args, (resource.RLIMIT_AS, before))

    def test_host_preparation_rejects_a_preexisting_tensorflow_runtime(self):
        with patch.object(verification, 'sys', SimpleNamespace(modules={'tensorflow': object()})):
            with self.assertRaisesRegex(RuntimeError, 'precede TensorFlow'):
                with verification.bounded_host_preparation():
                    self.fail('TensorFlow runtime was admitted under the host limit')
