"""Focused collector tests: no native games, no inference, no model updates."""
import importlib.util
import json
import os
import struct
import threading
import multiprocessing as mp
from pathlib import Path
from contextlib import contextmanager
import signal
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('counterfactual_collect_tests_target', Path(__file__).with_name('collect.py'))
c = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c)


def successful_child(kind, payload, directory, request, ready, root_match, close_in_child=()):
    directory = Path(directory)
    (directory / 'python-stack.txt').write_text('mock successful child\n')
    c.progress(directory / 'progress.json', dict(decisions=1, turn=5))
    ready.send(('ready', time.monotonic()))
    result = dict(payload['identity'], status='win', score=1., reason='terminal', adjudicated=False)
    c.write_once(directory / 'outcome.json', result)
    ready.send(('complete', result))
    time.sleep(30)  # Result must survive cleanup termination.


def timed_out_child(kind, payload, directory, request, ready, root_match, close_in_child=()):
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    directory = Path(directory)
    (directory / 'python-stack.txt').write_text('mock blocked native call\n')
    c.progress(directory / 'progress.json', dict(decisions=37, prefix_decisions=20, turn=9))
    ready.send(('ready', time.monotonic()))
    time.sleep(30)


class EchoService:
    def __init__(self, *, fail=False, entered=None, release=None):
        self.calls = []
        self.fail, self.entered, self.release = fail, entered, release

    def predict(self, batch, *, version, identity, unbatched=False):
        self.calls.append((version, identity, unbatched, batch))
        if self.entered is not None:
            self.entered.set()
        if self.release is not None and not self.release.wait(2):
            raise TimeoutError('Test release was never signalled')
        if self.fail:
            raise ValueError('specific fake service fault')
        return dict(batch=batch, version=version, identity=identity, unbatched=unbatched)


def isolated_fake_service(connection, fail=False):
    from patchwork_automaton.neural.inference_processes import bridge_requests
    bridge_requests(connection, EchoService(fail=fail), threading.Event())


def fake_root_using_actual_client(row, directory, batcher, ready):
    ready.send(('ready', time.monotonic()))
    response = batcher.predict(dict(payload=b'private-numerical-fixture' * 12000),
        version=0, identity=('fixture-session', row['root_id'], 'P0'), unbatched=True)
    assert response['identity'][1] == row['root_id']
    result = dict(row, status='no_root', reason='terminal_before_root', mock_inference=True)
    c.write_once(Path(directory) / 'root.json', result)
    return result


def fake_root_with_malformed_request(row, directory, batcher, ready):
    from patchwork_automaton.rl.inference_transport import send_message, recv_message
    ready.send(('ready', time.monotonic()))
    send_message(batcher.connection, ('invalid-local-envelope',), timeout=.5)
    try:
        recv_message(batcher.connection, timeout=.5)
    except EOFError as error:
        raise RuntimeError('expected eager EOF after local envelope rejection') from error
    raise AssertionError('Malformed local request unexpectedly received a response')


class FrozenTransportIntegrationTests(unittest.TestCase):
    """Use the actual pinned client/service bridge, not a handwritten envelope mock.

    These tests intentionally fail against the working tree's old four-field
    client. Run with the immutable project-v3 on PYTHONPATH (or its verified
    read-only API mirror). No game engine, TensorFlow, model or updates are used.
    """
    def setUp(self):
        from patchwork_automaton.rl.rustmage_processes import _RemoteInference, InferenceProtocolError
        from patchwork_automaton.rl.inference_transport import send_message, recv_message
        from patchwork_automaton.neural.inference_processes import bridge_requests
        self.Client, self.ProtocolError = _RemoteInference, InferenceProtocolError
        self.send_message, self.recv_message, self.bridge = send_message, recv_message, bridge_requests
        self.assertTrue(hasattr(self.Client, 'reset') and hasattr(self.Client, 'invalidate'))

    @contextmanager
    def running_service(self, service):
        server, worker = mp.get_context('fork').Pipe()
        stopping = threading.Event()
        thread = threading.Thread(target=self.bridge, args=(server, service, stopping))
        thread.start()
        client = self.Client(worker, timeout=.8)
        try:
            yield client
        finally:
            if service.release is not None:
                service.release.set()
            client.invalidate()
            stopping.set()
            thread.join(2)
            server.close()
            self.assertFalse(thread.is_alive(), 'Fake service was not drained')

    @contextmanager
    def running_relay(self, upstream, *, timeout=.5):
        server, child = mp.get_context('fork').Pipe()
        stopping = threading.Event(); errors = []
        with patch.object(c, '_worker_batcher', upstream, create=True):
            thread = threading.Thread(target=c._relay, args=(server, stopping, errors))
            thread.start()
            client = self.Client(child, timeout=timeout)
            try:
                yield client, errors, thread
            finally:
                client.invalidate()
                stopping.set()
                thread.join(2)
                server.close()
                self.assertFalse(thread.is_alive(), 'Disposable relay was not drained')

    def test_actual_framed_client_multiframe_correlation_and_reset(self):
        service = EchoService()
        with self.running_service(service) as upstream:
            with self.running_relay(upstream) as (child, errors, _):
                for index in range(2):
                    identity = ('private-session', f'root-{index}', 'P1')
                    batch = dict(payload=bytes([index]) * 300000)
                    result = child.predict(batch, version=7+index, identity=identity, unbatched=True)
                    self.assertEqual(result, dict(batch=batch, version=7+index, identity=identity, unbatched=True))
                    if index == 0:
                        child.reset(123)
                self.assertEqual(child._sequence, 3)
                self.assertEqual(upstream._sequence, 2)
                self.assertNotEqual(child._session, upstream._session)
                self.assertFalse(errors)
            self.assertFalse(upstream.broken)
            self.assertEqual(len(service.calls), 2)

    def test_specific_service_error_reaches_child_and_supervisor_evidence(self):
        with self.running_service(EchoService(fail=True)) as upstream:
            with self.running_relay(upstream) as (child, errors, _):
                with self.assertRaisesRegex(RuntimeError, 'specific fake service fault'):
                    child.predict({'private': 1}, version=0, identity='root-A')
                self.assertTrue(errors)
                self.assertIn('specific fake service fault', errors[0])
                self.assertFalse(upstream.broken)  # An identified error response is a complete exchange.

    def test_wrong_upstream_request_id_invalidates_channel(self):
        server, worker = mp.get_context('fork').Pipe()
        def mismatch():
            request = self.recv_message(server, timeout=1)
            self.assertEqual(request[0], 'inference-v1')
            self.assertEqual(len(request), 6)
            self.send_message(server, (request[0], ('wrong-session', 1), *request[2:4], True, {'bad': True}), timeout=1)
            server.close()
        thread = threading.Thread(target=mismatch); thread.start()
        upstream = self.Client(worker, timeout=.8)
        try:
            with self.running_relay(upstream) as (child, errors, _):
                with self.assertRaisesRegex(RuntimeError, 'does not match its request'):
                    child.predict({}, version=0, identity='root-B')
                self.assertTrue(errors)
                self.assertTrue(upstream.broken)
                with self.assertRaises(self.ProtocolError):
                    upstream.predict({}, version=0, identity='forbidden reuse')
        finally:
            upstream.invalidate(); thread.join(2)
            self.assertFalse(thread.is_alive())

    def test_discarded_child_timeout_drains_before_fresh_child_reuses_worker(self):
        entered, release = threading.Event(), threading.Event()
        service = EchoService(entered=entered, release=release)
        with self.running_service(service) as upstream:
            with self.running_relay(upstream, timeout=.04) as (child, errors, thread):
                try:
                    with self.assertRaises(TimeoutError):
                        child.predict({'old': True}, version=0, identity='timed-out-child')
                    self.assertTrue(entered.is_set())
                    self.assertTrue(child.broken)
                finally:
                    release.set()
                thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertFalse(errors)
            self.assertFalse(upstream.broken)
            with self.running_relay(upstream) as (fresh, errors, _):
                result = fresh.predict({'new': True}, version=0, identity='fresh-child')
                self.assertEqual(result['batch'], {'new': True})
                self.assertEqual(result['identity'], 'fresh-child')
                self.assertFalse(errors)
            self.assertEqual(upstream._sequence, 2)

    def test_malformed_local_envelope_never_reaches_upstream(self):
        service = EchoService()
        with self.running_service(service) as upstream:
            with self.running_relay(upstream) as (child, errors, thread):
                self.send_message(child.connection, ('inference-v1', ('bad', 1), 0), timeout=.5)
                with self.assertRaises((EOFError, OSError)):
                    self.recv_message(child.connection, timeout=.5)
                thread.join(1)
                self.assertFalse(errors)
                self.assertEqual(upstream._sequence, 0)
            with self.running_relay(upstream) as (fresh, _, _):
                self.assertEqual(fresh.predict({'ok': 1}, version=0, identity='after-malformed')['batch'], {'ok': 1})

    def test_partial_local_frame_never_poisons_persistent_service_pipe(self):
        service = EchoService()
        with self.running_service(service) as upstream:
            with self.running_relay(upstream) as (child, errors, thread):
                os.write(child.connection.fileno(), struct.pack('!i', 1000) + b'incomplete')
                child.invalidate()
                thread.join(1)
                self.assertFalse(thread.is_alive())
                self.assertFalse(errors)
                self.assertEqual(upstream._sequence, 0)
            with self.running_relay(upstream) as (fresh, _, _):
                self.assertEqual(fresh.predict({'next': 2}, version=0, identity='after-partial')['batch'], {'next': 2})

    def _supervised(self, fail, malformed=False):
        server, worker = mp.get_context('fork').Pipe()
        service = mp.get_context('fork').Process(target=isolated_fake_service, args=(server, fail))
        service.start(); server.close()
        upstream = self.Client(worker, timeout=1)
        try:
            child_function = fake_root_with_malformed_request if malformed else fake_root_using_actual_client
            with tempfile.TemporaryDirectory() as directory, patch.object(c, '_worker_batcher', upstream, create=True), patch.object(c, '_root_child', child_function):
                row = dict(root_id='mock-root', seed=123)
                if fail or malformed:
                    with self.assertRaises(RuntimeError):
                        c._supervise('root', row, directory)
                    self.assertTrue((Path(directory) / 'failure.json').exists())
                    self.assertEqual((Path(directory) / 'inference-failure.json').exists(), fail)
                    expected = 'expected eager EOF' if malformed else 'specific fake service fault'
                    self.assertIn(expected, (Path(directory) / 'failure.json').read_text())
                    self.assertFalse((Path(directory) / 'root.json').exists())
                    if malformed:
                        self.assertEqual(upstream._sequence, 0)
                else:
                    result = c._supervise('root', row, directory)
                    self.assertTrue(result['mock_inference'])
                    self.assertEqual(upstream._sequence, 1)
                    self.assertEqual(c._supervise('root', row, directory), result)
                    self.assertEqual(upstream._sequence, 1)
        finally:
            upstream.invalidate(); service.join(2)
            if service.is_alive():
                service.terminate(); service.join(2)
            self.assertFalse(service.is_alive())

    def test_supervisor_actual_client_publishes_and_reuses_without_new_request(self):
        self._supervised(False)

    def test_supervisor_actual_client_retains_and_stops_on_service_failure(self):
        self._supervised(True)

    def test_supervisor_closes_unused_fork_endpoint_and_records_prompt_protocol_eof(self):
        self._supervised(False, malformed=True)


class ArtifactTests(unittest.TestCase):
    def test_write_once_reuses_exact_bytes_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'row.json'
            c.write_once(path, {'x': 1})
            before = path.stat().st_mtime_ns
            c.write_once(path, {'x': 1})
            self.assertEqual(before, path.stat().st_mtime_ns)
            with self.assertRaises(ValueError):
                c.write_once(path, {'x': 2})
            self.assertEqual(json.loads(path.read_text()), {'x': 1})

    def test_nonfinite_json_never_publishes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'row.json'
            with self.assertRaises(ValueError):
                c.write_once(path, {'bad': float('nan')})
            self.assertFalse(path.exists())

    def test_evidence_detects_changed_original_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'attempt.json'
            c.write_once(path, {'seed': 1})
            c.freeze_evidence(directory)
            path.write_text('{"seed":2}')
            with self.assertRaises(ValueError):
                c.freeze_evidence(directory)


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.identity = dict(root_id='root-0000', bank='discovery', action_index=0, replicate=0,
                             policy_seeds=[1, 2], root_json_sha256='a' * 64, action_sha256='b' * 64)

    def test_focal_scores_and_adjudications(self):
        for status, score in [('win', 1.), ('loss', 0.), ('draw', .5)]:
            row = dict(self.identity, status=status, score=score, reason='terminal', adjudicated=False)
            self.assertEqual(c.validate_outcome(row, self.identity), row)
        row = dict(self.identity, status='draw', score=.5, reason='wall_clock_timeout', adjudicated=True)
        c.validate_outcome(row, self.identity)
        for update in ({'score': 0}, {'action_index': 1}, {'bank': 'validation'}, {'adjudicated': False},
                       {'reason': 'inference_error'}, {'status': 'error'}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                c.validate_outcome(dict(row, **update), self.identity)

    def test_terminal_score_uses_learner_seat_not_p0(self):
        views = [SimpleNamespace(terminal=True, outcome=SimpleNamespace(won=p == 1, draw=False))
                 for p in range(2)]
        self.assertEqual(c._terminal(views, 1)['score'], 1.)
        self.assertEqual(c._terminal(views, 0)['score'], 0.)

    def test_absolute_limits_keep_prefix_and_terminal_at_last_decision(self):
        view = SimpleNamespace(turn=50, terminal=False)
        self.assertIsNone(c._limit([view], 5999))
        self.assertEqual(c._limit([view], 6000), 'decision_limit')
        view.terminal = True
        self.assertIsNone(c._limit([view], 6000))
        view.turn = 51
        self.assertEqual(c._limit([view], 6000), 'turn_limit')

    def test_complete_action_index_hash_and_common_random_numbers(self):
        root = dict(root_id='root-0003', index=3, root_json_sha256='a' * 64,
                    actions=[dict(kind='Pass'), dict(kind='Attack', card=7)])
        first = c.outcome_identity(root, 'collect', 'discovery', 0, 3)
        second = c.outcome_identity(root, 'collect', 'discovery', 1, 3)
        self.assertEqual(first['policy_seeds'], second['policy_seeds'])
        self.assertNotEqual(first['action_sha256'], second['action_sha256'])
        with self.assertRaises(ValueError):
            c.outcome_identity(root, 'collect', 'discovery', 2, 3)


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.identity = dict(root_id='root-0000', bank='discovery', action_index=0, replicate=0,
                             policy_seeds=[1, 2], root_json_sha256='a' * 64, action_sha256='b' * 64)
        self.payload = dict(identity=self.identity, root={})

    def test_committed_success_survives_child_cleanup_and_is_never_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(c, '_child_entry', successful_child), patch.object(c, 'GAME_SECONDS', .5):
                result = c._supervise('continuation', self.payload, directory)
            self.assertEqual(result['score'], 1.)
            with patch.object(c, '_child_entry', side_effect=AssertionError('successful identity replayed')):
                reused = c._supervise('continuation', self.payload, directory)
            self.assertEqual(result, reused)

    def test_hard_native_timeout_publishes_draw_with_original_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(c, '_child_entry', timed_out_child), patch.object(c, 'GAME_SECONDS', .05):
                result = c._supervise('continuation', self.payload, directory)
            self.assertEqual(result['reason'], 'wall_clock_timeout')
            self.assertEqual(result['score'], .5)
            self.assertEqual(result['decisions'], 37)
            self.assertEqual(result['prefix_decisions'], 20)
            self.assertTrue((Path(directory) / 'attempt.json').exists())
            self.assertTrue((Path(directory) / 'python-stack.txt').exists())

    def test_unresolved_attempt_is_not_blindly_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            c.write_once(Path(directory) / 'attempt.json', {'original': True})
            with self.assertRaisesRegex(RuntimeError, 'Unresolved original attempt'):
                c._supervise('continuation', self.payload, directory)


class AuditTests(unittest.TestCase):
    def make_missing_root_dataset(self, directory):
        directory = Path(directory)
        spec = dict(deck_ids=[f'deck-{n}' for n in range(10)], parent_policy_sha256='c' * 64)
        planned = c.schedule(spec['deck_ids'], 'collect')
        c.write_once(directory / 'schedule.json', dict(schedule=planned, schedule_sha256=c.digest(planned)))
        roots = []
        for row in planned:
            root_dir = directory / 'roots' / row['root_id']
            saved = dict(row, status='no_root', reason='terminal_before_root')
            c.write_once(root_dir / 'root.json', saved)
            c.write_once(root_dir / 'attempt.json', dict(identity=row))
            c.freeze_evidence(root_dir)
            roots.append(dict(saved, root_json_path=str(root_dir / 'root.json'),
                root_json_sha256=c.sha256(root_dir / 'root.json'), outcomes={bank: [] for bank in c.BANKS},
                outcome_sha256={}))
        data = dict(version=c.VERSION, phase='collect', roots=roots, root_attempts=200,
            selected_roots=0, continuation_count=0, parent_policy_sha256=spec['parent_policy_sha256'],
            schedule_sha256=c.digest(planned), inference_weights_sha256='d' * 64,
            inference=dict(weights_sha256='d' * 64, device='/CPU:0', version=0,
                           replicas=[dict(weights_sha256='d' * 64) for _ in range(4)]))
        c.write_once(directory / 'dataset.json', data)
        return spec

    def test_missing_roots_stay_in_denominator_without_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = self.make_missing_root_dataset(directory)
            result = c.audit_dataset(Path(directory) / 'dataset.json', spec)
            self.assertEqual(result['root_attempts'], 200)
            self.assertEqual(result['selected_roots'], 0)
            self.assertEqual(result['continuation_count'], 0)

    def test_extra_attempt_or_changed_private_evidence_blocks_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = self.make_missing_root_dataset(directory)
            extra = Path(directory) / 'roots/root-0000/discovery/action-0/rep-00/attempt.json'
            c.write_once(extra, {'unexpected': True})
            with self.assertRaisesRegex(ValueError, 'Unaccounted'):
                c.audit_dataset(Path(directory) / 'dataset.json', spec)

    def test_changed_model_pin_blocks_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = self.make_missing_root_dataset(directory)
            spec['parent_policy_sha256'] = 'e' * 64
            with self.assertRaisesRegex(ValueError, 'provenance'):
                c.audit_dataset(Path(directory) / 'dataset.json', spec)


if __name__ == '__main__':
    unittest.main()
