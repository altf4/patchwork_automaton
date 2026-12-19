"""Small, isolated ten-deck imitation verification for a mature identity policy.

No PPO updates or production checkpoint writes. Every script observation is the
acting seat's redacted view. Teacher labels must exist in the unchanged native
candidate set. Both seats of each attempted game stay in one partition.
"""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import ctypes as C
from dataclasses import replace
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import struct
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS, standard_deck
from patchwork_automaton.rl.hartford_evaluation import atomic_json, sha256, outcome_summary

DECKS = tuple(HARTFORD_DECKS)
VERSION = 'hartford-current-identity-imitation-verification-v1'


def emit(phase, **values):
    print(json.dumps(dict(phase=phase, **values), allow_nan=False), flush=True)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Existing artifact differs: {path}')
    else:
        atomic_json(path, value)


def schedule(seed, *, smoke=False, evaluation=False):
    rows = []
    pairs = [(a, b) for a in DECKS for b in DECKS]
    if smoke:
        pairs = [(d, DECKS[(i + 1) % len(DECKS)]) for i, d in enumerate(DECKS)]
    repeats = 1 if evaluation or smoke else 5
    strata = [(seat, start) for seat in (0, 1) for start in (0, 1)]
    if smoke and not evaluation:
        strata = [(0, 0), (1, 1)]
    for a, b in pairs:
        for seat, start in strata:
            for repeat in range(repeats):
                index = len(rows)
                decks = [b, b]
                decks[seat] = a
                partition = ('validation' if repeat == 4 else 'training')
                if smoke:
                    partition = 'validation' if DECKS.index(a) % 5 == 4 else 'training'
                rows.append(dict(index=index, seed=seed + index, decks=decks,
                    deck_catalog='hartford', learner_deck=a, opponent_deck=b,
                    learner_seat=seat, starting_player=f'P{start}',
                    partition='evaluation' if evaluation else partition,
                    opponent_kind='scripted'))
    return rows


def read_frames(path):
    """Read complete saved decisions; report a killed child's final partial frame."""
    records = []
    valid_bytes = 0
    with Path(path).open('rb') as stream:
        while True:
            header = stream.read(8)
            if not header:
                break
            if len(header) != 8:
                break
            length = struct.unpack('<Q', header)[0]
            if not 0 < length <= 64 * 1024 * 1024:
                raise ValueError('Invalid decision frame length')
            payload = stream.read(length)
            if len(payload) != length:
                break
            item = pickle.loads(payload)
            from patchwork_automaton.neural.compact_identity import IdentityDecision
            record = item['record']
            if not isinstance(record, IdentityDecision) or len(record.roles) < 2:
                raise ValueError('Expected a current identity choice record')
            if not 0 <= record.action < len(record.roles) or item['player'] not in (0, 1):
                raise ValueError('Invalid teacher label or seat')
            records.append(item)
            valid_bytes = stream.tell()
    return records, valid_bytes, Path(path).stat().st_size - valid_bytes


def _teacher_child(connection, row, records_path, progress_path, trace_path):
    import faulthandler
    from patchwork_automaton.baselines.hartford import HartfordBaseline
    from patchwork_automaton.backends.rustmage import domain_action, _plain
    from patchwork_automaton.core import Handle
    from patchwork_automaton.neural.direct_standard import library, check, string, arrays, Metadata
    from patchwork_automaton.neural.compact_identity import IdentityEncoder
    from patchwork_automaton.neural.compact_standard import KINDS
    from patchwork_automaton.neural.rustmage_observation import learning_observation
    lib = library()
    handle = None
    started = time.monotonic()
    result = dict(row, status='error', decisions=0, actions={})
    counts = Counter()
    with open(trace_path, 'w') as trace, open(records_path, 'xb', buffering=0) as output:
        faulthandler.register(signal.SIGUSR1, file=trace, all_threads=True)
        try:
            cards = [[c.name for c in standard_deck(d, catalog='hartford').cards
                      for _ in range(c.quantity)] for d in row['decks']]
            handle = check(lib, lib.ds_new(json.dumps(dict(decks=cards, seed=row['seed'],
                starting_player=row['starting_player'], deck_rules='Constructed')).encode()))
            scripts = [HartfordBaseline(d) for d in row['decks']]
            encoder = IdentityEncoder()
            while True:
                view = check(lib, lib.ds_observe(handle, 0))
                try:
                    meta = Metadata()
                    check(lib, lib.ds_metadata(view, C.byref(meta)))
                    result.update(turn=int(meta.turn), final_life=[int(meta.life0), int(meta.life1)])
                    if meta.outcome != -1 or meta.turn > 50 or result['decisions'] >= 6000:
                        winner = None if meta.outcome in (-1, 2) else int(meta.outcome)
                        result.update(status='draw' if winner is None else 'win' if winner == 0 else 'loss',
                            winner_seat=winner, draw=winner is None, adjudicated=meta.outcome == -1,
                            reason='terminal' if meta.outcome != -1 else 'turn_limit'
                            if meta.turn > 50 else 'decision_limit')
                        break
                    actor = int(meta.actor)
                    if actor not in (0, 1):
                        raise ValueError('Expected exactly one prompted player')
                    if actor != 0:
                        lib.ds_view_free(view)
                        view = None
                        view = check(lib, lib.ds_observe(handle, actor))
                    raw = json.loads(string(lib, lib.ds_debug_json(view)))
                    fake = SimpleNamespace(session=f'imitation-{row["seed"]}',
                        handle=Handle('rustmage', 'game', str(row['index'])), _raw=lambda _: raw)
                    obs = learning_observation(fake, f'P{actor}')
                    response = scripts[actor].choose(obs)
                    option = next(o for o in obs.decision.options if o.id == response.option)
                    action = _plain(option.constraints['action'] if option.kind == 'finite'
                                    else domain_action(option, response.value))
                    size = C.c_size_t()
                    check(lib, lib.ds_prepare(view, False, C.byref(size)))
                    if size.value > 1:
                        choices = encoder.expand_options(obs.decision)
                        native = [json.loads(string(lib, lib.ds_choice_debug_json(view, i)))
                                  for i in range(size.value)]
                        if [_plain(a) for _, a in choices] != native:
                            raise ValueError('Native/Python candidate order differs')
                        matches = [i for i, candidate in enumerate(native) if candidate == action]
                        if len(matches) != 1:
                            raise ValueError('Teacher action is not exactly one retained candidate')
                        index = matches[0]
                        dense = arrays(lib, lib.ds_encode(view))
                        record = encoder.enrich(obs, choices, dense)['_compact']
                        record = replace(record, action=index, deck=DECKS.index(row['decks'][actor]),
                            kind=int(dense['candidates'][index, :KINDS].argmax()))
                        payload = pickle.dumps(dict(record=record, player=actor,
                            action_kind=action['kind'], decision_kind=obs.decision.kind), protocol=5)
                        output.write(struct.pack('<Q', len(payload)) + payload)
                    counts[f'p{actor}:{action["kind"]}'] += 1
                    check(lib, lib.ds_apply_script(handle, view, json.dumps(action, separators=(',', ':')).encode()))
                    result['decisions'] += 1
                    if result['decisions'] % 25 == 0:
                        atomic_json(progress_path, dict(result, actions=dict(counts)))
                finally:
                    if view:
                        lib.ds_view_free(view)
        except BaseException:
            result.update(status='error', error=traceback.format_exc())
        finally:
            if handle:
                lib.ds_free(handle)
            output.flush()
            os.fsync(output.fileno())
            result.update(seconds=time.monotonic() - started, actions=dict(counts))
            connection.send(result)
            connection.close()


def collect_one(task):
    row, folder = task
    folder = Path(folder)
    directory = folder / f'game-{row["index"]:06d}'
    directory.mkdir(parents=True, exist_ok=True)
    outcome = directory / 'outcome.json'
    records_path = directory / 'decisions.bin'
    if outcome.exists():
        result = json.loads(outcome.read_text())
        validate_teacher_row(result, row)
        return result
    if records_path.exists():
        raise RuntimeError(f'Uncommitted attempt requires review: {directory}')
    from patchwork_automaton.neural.direct_standard import library
    library()  # Validate the pinned native bridge before the bounded child starts.
    context = mp.get_context('fork')
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_teacher_child, args=(child, row, str(records_path),
        str(directory / 'progress.json'), str(directory / 'python-stack.txt')))
    started = time.monotonic()
    process.start()
    child.close()
    try:
        if parent.poll(max(0., 20. - (time.monotonic() - started))):
            result = parent.recv()
            process.join(1)
        else:
            if process.is_alive():
                os.kill(process.pid, signal.SIGUSR1)
                time.sleep(.02)
                process.terminate()
                process.join(1)
            if process.is_alive():
                process.kill()
                process.join(1)
            previous = json.loads((directory / 'progress.json').read_text()) if (directory / 'progress.json').exists() else {}
            result = dict(row, status='draw', draw=True, winner_seat=None,
                adjudicated=True, reason='wall_clock_timeout', timeout_seconds=20,
                decisions=previous.get('decisions', 0), turn=previous.get('turn'),
                actions=previous.get('actions', {}), seconds=time.monotonic() - started)
        if not records_path.exists():
            raise RuntimeError('Teacher child produced no decision file')
        records, valid, truncated = read_frames(records_path)
        if truncated and result.get('reason') != 'wall_clock_timeout':
            raise ValueError('A non-timeout attempt has a truncated decision frame')
        result.update(records_path=str(records_path.resolve()), records_sha256=sha256(records_path),
            samples=len(records), valid_prefix_bytes=valid, truncated_tail_bytes=truncated,
            samples_by_seat=dict(Counter(str(item['player']) for item in records)),
            compact_bytes=sum(item['record'].nbytes for item in records),
            diagnostics=str(directory.resolve()))
        write_once(outcome, result)
        validate_teacher_row(result, row)
        return result
    except BaseException:
        write_once(directory / 'failure.json', dict(row=row, error=traceback.format_exc()))
        raise
    finally:
        if process.is_alive():
            process.kill()
            process.join(1)
        parent.close()


def validate_teacher_row(result, expected):
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError('Teacher game differs from pinned schedule')
    if result.get('status') not in ('win', 'loss', 'draw'):
        raise RuntimeError(result.get('error', 'Teacher game failed'))
    if sha256(result['records_path']) != result['records_sha256']:
        raise ValueError('Saved teacher records changed')
    records, valid, truncated = read_frames(result['records_path'])
    if (len(records), valid, truncated) != (result['samples'], result['valid_prefix_bytes'], result['truncated_tail_bytes']):
        raise ValueError('Saved teacher record counts changed')
    if not records:
        raise ValueError('Teacher attempt supplied no valid choices')
    if truncated and result.get('reason') != 'wall_clock_timeout':
        raise ValueError('Unexplained truncated teacher record')


def collect(args):
    expected = schedule(args.seed, smoke=args.smoke)
    write_once(args.output / 'teacher-schedule.json', expected)
    if (args.output / 'dataset.json').exists():
        data = json.loads((args.output / 'dataset.json').read_text())
        if len(data['games']) != len(expected):
            raise ValueError('Existing teacher game count differs')
        for row, planned in zip(data['games'], expected):
            validate_teacher_row(row, planned)
        return
    started = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        # Admit one bounded wave at a time. A new teacher/engine fault stops
        # further admissions while the already running games finish durably.
        for first in range(0, len(expected), args.workers):
            futures = [pool.submit(collect_one, (row, str(args.output / 'teacher-games')))
                       for row in expected[first:first + args.workers]]
            for future in as_completed(futures):
                rows.append(future.result())
                if len(rows) % 20 == 0:
                    emit('teacher_collection', completed=len(rows), total=len(expected), seconds=time.monotonic() - started)
    rows.sort(key=lambda r: r['index'])
    result = dict(games=rows, seconds=time.monotonic() - started,
        adjudications=dict(Counter(r['reason'] for r in rows if r.get('adjudicated'))),
        partitions={p: dict(games=sum(r['partition'] == p for r in rows),
            samples=sum(r['samples'] for r in rows if r['partition'] == p)) for p in ('training', 'validation')})
    write_once(args.output / 'dataset.json', result)
    emit('teacher_collection_complete', **{k: v for k, v in result.items() if k != 'games'})


def metrics(loss, hits, decks, kinds, game_ids):
    def summarize(mask):
        return dict(samples=int(np.sum(mask)), cross_entropy=float(np.mean(loss[mask])), accuracy=float(np.mean(hits[mask])))
    return dict(overall=summarize(np.ones(len(loss), bool)),
        non_pass=summarize(kinds != 'Pass') if np.any(kinds != 'Pass') else None,
        decks={d: summarize(decks == i) for i, d in enumerate(DECKS) if np.any(decks == i)},
        action_kinds={k: summarize(kinds == k) for k in sorted(set(kinds))},
        macro_action_kind_accuracy=float(np.mean([np.mean(hits[kinds == k]) for k in set(kinds)])),
        games={str(g): summarize(game_ids == g) for g in sorted(set(game_ids))})


def setup_model(args, device):
    if sha256(args.parent) != args.parent_sha256:
        raise ValueError('Parent policy hash changed')
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    configure_runtime(device, hide_gpu=device == 'cpu')
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    with device_scope(device):
        policy = StandardPolicy.load(args.parent)
    if type(policy.model) is not CompactIdentityActorCritic or policy.model.use_rules or not policy.model.use_identity:
        raise ValueError('Expected the exact identity-only compact architecture')
    return policy


def iter_teacher_records(row):
    """Yield one complete retained decision at a time, checking its exact prefix.

    A timed-out writer may leave a partial final frame. Its recorded bytes stay
    untouched and are excluded only according to the original outcome metadata.
    """
    from patchwork_automaton.neural.compact_identity import IdentityDecision
    path = Path(row['records_path'])
    if sha256(path) != row['records_sha256']:
        raise ValueError('Saved teacher records changed')
    valid = row['valid_prefix_bytes']
    truncated = row['truncated_tail_bytes']
    if valid + truncated != path.stat().st_size or (truncated and row.get('reason') != 'wall_clock_timeout'):
        raise ValueError('Saved teacher prefix boundary differs')
    count = compact_bytes = 0
    seats = Counter()
    with path.open('rb') as stream:
        while stream.tell() < valid:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError('Incomplete frame inside the retained prefix')
            length = struct.unpack('<Q', header)[0]
            if not 0 < length <= 64 * 1024 * 1024 or stream.tell() + length > valid:
                raise ValueError('Invalid frame inside the retained prefix')
            payload = stream.read(length)
            if len(payload) != length:
                raise ValueError('Truncated frame inside the retained prefix')
            item = pickle.loads(payload)
            record = item['record']
            if not isinstance(record, IdentityDecision) or len(record.roles) < 2:
                raise ValueError('Expected a current identity choice record')
            if not 0 <= record.action < len(record.roles) or item['player'] not in (0, 1):
                raise ValueError('Invalid teacher label or seat')
            count += 1
            compact_bytes += record.nbytes
            seats[str(item['player'])] += 1
            yield item
    if count != row['samples'] or compact_bytes != row['compact_bytes'] or dict(seats) != row['samples_by_seat']:
        raise ValueError('Saved teacher stream accounting differs')
    if count == 0:
        raise ValueError('Teacher attempt supplied no valid choices')


def packed_array_hashes(arrays):
    hashes = {}
    for key, value in arrays.items():
        digest = hashlib.sha256()
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(value).reshape(-1)).cast('B'))
        hashes[key] = digest.hexdigest()
    return hashes


@contextmanager
def bounded_host_preparation(maximum_virtual_bytes=8 * 1024 ** 3):
    """Temporarily strengthen host admission before TensorFlow starts.

    Leave the hard address-space limit unchanged and restore the original soft
    limit on success or failure. This protects the guest from Python/NumPy host
    allocation spikes in addition to the unchanged physical-memory guard.
    """
    import resource
    if 'tensorflow' in sys.modules:
        raise RuntimeError('Bounded host input preparation must precede TensorFlow import')
    previous = resource.getrlimit(resource.RLIMIT_AS)
    finite = [maximum_virtual_bytes] + [value for value in previous if value != resource.RLIM_INFINITY]
    admitted = min(finite)
    if admitted <= 0:
        raise ValueError('No host address space is admitted for input preparation')
    resource.setrlimit(resource.RLIMIT_AS, (admitted, previous[1]))
    try:
        yield admitted
    finally:
        resource.setrlimit(resource.RLIMIT_AS, previous)


def prepare_teacher_arrays(args, *, maximum_bytes=1024 ** 3):
    import resource
    previous = resource.getrlimit(resource.RLIMIT_AS)
    try:
        with bounded_host_preparation() as virtual_limit:
            result = _prepare_teacher_arrays(args, maximum_bytes=maximum_bytes)
    except MemoryError as error:
        raise MemoryError('Host input preparation exceeded its scoped 8 GiB address-space admission; no training update was attempted') from error
    restored = resource.getrlimit(resource.RLIMIT_AS)
    if restored != previous:
        raise RuntimeError('Host input preparation did not restore the original address-space limits')
    result[-1].update(host_preparation_virtual_limit_bytes=virtual_limit,
        address_space_limit_before=list(previous), address_space_limit_after=list(restored),
        address_space_limit_restored=True)
    return result


def _prepare_teacher_arrays(args, *, maximum_bytes=1024 ** 3):
    """Identical codec packing without retaining the complete decoded dataset.

    Append records in the original per-partition order. Finish and release each
    builder before preparing the other partition or importing TensorFlow. The
    existing combined one-GiB encoded-input admission remains unchanged.
    """
    from patchwork_automaton.neural.compact_identity import PackedBuilder
    from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
    data = json.loads((args.output / 'dataset.json').read_text())
    expected = schedule(args.seed, smoke=args.smoke)
    if len(data['games']) != len(expected):
        raise ValueError('Incomplete teacher dataset')
    for row, planned in zip(data['games'], expected):
        if any(row.get(key) != value for key, value in planned.items()):
            raise ValueError('Teacher game differs from pinned schedule')
        if row.get('status') not in ('win', 'loss', 'draw'):
            raise RuntimeError(row.get('error', 'Teacher game failed'))
    started = time.monotonic()
    stores = {}
    counts = {}
    held_kinds, held_games = [], []
    admitted_bytes = 0
    reclaimer = HostMemoryReclaimer()
    for partition in ('training', 'validation'):
        remaining = maximum_bytes - admitted_bytes
        if remaining <= 0:
            raise ValueError(f'Combined encoded training/holdout arrays exceed admitted {maximum_bytes} bytes')
        builder = PackedBuilder(max_bytes=remaining)
        games = 0
        for row in data['games']:
            if row['partition'] != partition:
                continue
            for item in iter_teacher_records(row):
                builder.append(item['record'])
                if partition == 'validation':
                    held_kinds.append(item['action_kind'])
                    held_games.append(row['index'])
            games += 1
            if games % 100 == 0:
                emit('packing_inputs', partition=partition, games=games,
                    decisions=builder.count, encoded_bytes_so_far=builder.bytes,
                    previously_admitted_bytes=admitted_bytes)
        counts[partition] = builder.count
        arrays = builder.finish()
        del builder
        released = reclaimer.release('imitation_' + partition + '_packed')
        size = sum(value.nbytes for value in arrays.values())
        admitted_bytes += size
        if admitted_bytes > maximum_bytes:
            raise ValueError(f'Combined encoded training/holdout arrays exceed admitted {maximum_bytes} bytes')
        stores[partition] = arrays
        emit('packed_partition', partition=partition, games=games,
            decisions=counts[partition], encoded_bytes=size, combined_encoded_bytes=admitted_bytes,
            host_rss_bytes=released['after']['process_bytes']['VmRSS'],
            host_rss_released_bytes=released['rss_released_bytes'])
    if not counts['training'] or not counts['validation']:
        raise ValueError('Both whole-game partitions must have choices')
    metadata = dict(train_choices=counts['training'], holdout_choices=counts['validation'],
        packed_bytes=admitted_bytes, maximum_encoded_bytes=maximum_bytes,
        packing_seconds=time.monotonic() - started,
        input_preparation='stream original ordered decisions through unchanged identity PackedBuilder',
        dataset_sha256=sha256(args.output / 'dataset.json'),
        packed_array_hashes={name: packed_array_hashes(arrays) for name, arrays in stores.items()})
    return stores['training'], stores['validation'], np.asarray(held_kinds), np.asarray(held_games), metadata


def admit(args):
    arrays, held_arrays, _, _, metadata = prepare_teacher_arrays(args)
    del arrays, held_arrays
    gc.collect()
    write_once(args.output / 'input-admission.json', dict(metadata, zero_training_updates=True))
    emit('input_admission_passed', packed_bytes=metadata['packed_bytes'],
        train_choices=metadata['train_choices'], holdout_choices=metadata['holdout_choices'])


def train(args):
    complete = args.output / 'training-complete.json'
    if complete.exists():
        result = json.loads(complete.read_text())
        for path, digest in result['artifacts'].items():
            if sha256(path) != digest:
                raise ValueError('Completed training artifact changed')
        return
    if (args.output / 'training-started.json').exists():
        raise RuntimeError('Interrupted imitation fit requires review; never silently rerun updates')
    arrays, held_arrays, held_kinds, held_games, preparation = prepare_teacher_arrays(args)
    admission_path = args.output / 'input-admission.json'
    if admission_path.exists():
        admission = json.loads(admission_path.read_text())
        for key in ('train_choices', 'holdout_choices', 'packed_bytes', 'maximum_encoded_bytes',
                    'dataset_sha256', 'packed_array_hashes', 'host_preparation_virtual_limit_bytes'):
            if admission[key] != preparation[key]:
                raise ValueError('Training inputs differ from read-only admission')
    policy = setup_model(args, 'gpu')
    import tensorflow as tf
    import keras
    from patchwork_automaton.neural.compact_identity_model import TensorStore
    from patchwork_automaton.neural.compact_standard_model import objective
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.devices import device_scope, assert_model_device
    model = policy.model
    critic_before = weights_digest(model.critic.get_weights())
    actor_before = weights_digest(model.actor.get_weights())
    training_count, heldout_count = preparation['train_choices'], preparation['holdout_choices']
    held_decks = held_arrays['deck'].copy()
    with device_scope('gpu'):
        store, held = TensorStore(arrays), TensorStore(held_arrays)
        packed_bytes = store.bytes + held.bytes
        packing_seconds = preparation['packing_seconds']
        del arrays, held_arrays
        from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
        HostMemoryReclaimer().release('imitation_inputs_uploaded')
        optimizer = keras.optimizers.Adam(args.learning_rate)
        optimizer.build(model.actor.trainable_variables)
    assert_model_device(model, 'gpu')
    def evaluate():
        losses, hits = [], []
        for first in range(0, heldout_count, args.batch):
            a, b = held_eval(np.arange(first, min(first + args.batch, heldout_count), dtype=np.int32))
            losses.extend(a.numpy()); hits.extend(b.numpy())
        return metrics(np.asarray(losses), np.asarray(hits), held_decks, held_kinds, held_games)
    @tf.function(input_signature=[tf.TensorSpec([None], tf.int32)])
    def held_eval(ids):
        batch = held.batch(ids)
        loss, hit, _ = objective(model.actor(batch, training=False), batch)
        return loss, hit
    @tf.function(input_signature=[tf.TensorSpec([None], tf.int32)])
    def step(ids):
        batch = store.batch(ids)
        with tf.GradientTape() as tape:
            losses, _, _ = objective(model.actor(batch, training=True), batch)
            loss = tf.reduce_mean(losses)
        gradients = tape.gradient(loss, model.actor.trainable_variables)
        for g in gradients:
            if g is None:
                raise ValueError('An actor variable has no imitation gradient')
            tf.debugging.assert_all_finite(tf.convert_to_tensor(g), 'Nonfinite imitation gradient')
        gradients, norm = tf.clip_by_global_norm(gradients, 1.)
        optimizer.apply_gradients(zip(gradients, model.actor.trainable_variables))
        return loss, norm
    with device_scope('gpu'):
        initial = evaluate()
        write_once(args.output / 'training-started.json', dict(parent=str(args.parent), parent_sha256=args.parent_sha256,
            actor_before=actor_before, critic_before=critic_before, dataset_sha256=sha256(args.output / 'dataset.json'),
            optimizer='fresh supervised Adam; actor only', learning_rate=args.learning_rate,
            iterations=int(optimizer.iterations), epochs=args.epochs, batch=args.batch,
            train_choices=training_count, holdout_choices=heldout_count,
            packed_bytes=packed_bytes, packing_seconds=packing_seconds, initial=initial,
            input_preparation=preparation['input_preparation'],
            packed_array_hashes=preparation['packed_array_hashes'],
            host_preparation_virtual_limit_bytes=preparation['host_preparation_virtual_limit_bytes']))
        emit('imitation_initial', overall=initial['overall'], non_pass=initial['non_pass'])
        rng = np.random.default_rng(args.seed)
        history = []
        for epoch in range(args.epochs):
            started = time.monotonic()
            order = rng.permutation(training_count).astype(np.int32)
            total = 0.
            norms = []
            for first in range(0, training_count, args.batch):
                ids = order[first:first + args.batch]
                loss, norm = step(ids)
                total += float(loss) * len(ids)
                norms.append(float(norm))
            if weights_digest(model.critic.get_weights()) != critic_before:
                raise ValueError('Imitation unexpectedly changed the critic')
            row = dict(epoch=epoch + 1, seconds=time.monotonic() - started,
                training_cross_entropy=total / training_count, gradient_norm_mean=float(np.mean(norms)),
                optimizer_iterations=int(optimizer.iterations), validation=evaluate())
            history.append(row)
            write_once(args.output / f'epoch-{epoch + 1}.json', row)
            emit('imitation_epoch', epoch=epoch + 1, seconds=row['seconds'],
                training_cross_entropy=row['training_cross_entropy'], validation=row['validation']['overall'])
        target = args.output / 'imitation-final.keras'
        if target.exists():
            raise FileExistsError(target)
        policy.save(target)
        np.savez(args.output / 'supervised-optimizer.npz', **{f'v{i}': np.asarray(v) for i, v in enumerate(optimizer.variables)})
        write_once(args.output / 'supervised-rng.json', rng.bit_generator.state)
        for variable in model.weights + list(optimizer.variables):
            if not np.isfinite(np.asarray(variable)).all():
                raise ValueError('Saved model or supervised Adam contains nonfinite values')
        artifacts = [target, target.with_suffix('.manifest.json'), args.output / 'supervised-optimizer.npz', args.output / 'supervised-rng.json']
        result = dict(parent_sha256=args.parent_sha256, initial=initial, epochs=history,
            actor_before=actor_before, actor_after=weights_digest(model.actor.get_weights()),
            critic_before=critic_before, critic_after=weights_digest(model.critic.get_weights()),
            artifacts={str(p.resolve()): sha256(p) for p in artifacts}, fixed_final_epoch=args.epochs,
            original_optimizers_untouched=True, supervised_optimizer='fresh Adam; actor only')
        write_once(complete, result)


def validate_eval_row(row, planned):
    if any(row.get(k) != v for k, v in planned.items()):
        raise ValueError('Evaluation outcome differs from pinned schedule')
    if row.get('status') not in ('win', 'loss', 'draw'):
        raise RuntimeError(row.get('error', 'Evaluation failed'))
    if row.get('trajectories') != []:
        raise ValueError('Strength evaluation must not create training trajectories')
    winner = row.get('winner_seat')
    if row.get('draw') is not (winner is None) or row.get('learner_won') is not (winner == planned['learner_seat']):
        raise ValueError('Evaluation focal outcome is inconsistent')


async def evaluate_stage(args, policy, stage):
    from patchwork_automaton.baselines.hartford import HartfordBaseline
    from patchwork_automaton.rl.rustmage_processes import ProcessGameCollector
    directory = args.output / f'evaluation-{stage}'
    directory.mkdir(exist_ok=True)
    expected = schedule(args.eval_seed, smoke=args.smoke, evaluation=True)
    write_once(directory / 'schedule.json', expected)
    rows, missing = [], []
    for planned in expected:
        path = directory / 'outcomes' / f'game-{planned["index"]}.json'
        handoff = directory / 'handoffs' / f'game-{planned["index"]}.json'
        if path.exists():
            row = json.loads(path.read_text())
            validate_eval_row(row, planned)
            original = json.loads(handoff.read_text())
            payload = json.dumps(original['row'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            if hashlib.sha256(payload).hexdigest() != original['sha256']:
                raise ValueError('Completed evaluation handoff hash differs')
            telemetry = {'worker_cpu_seconds', 'worker_inference_seconds', 'worker_inference_requests', 'worker_pid'}
            if {k:v for k,v in row.items() if k not in telemetry} != original['row']:
                raise ValueError('Evaluation handoff gameplay differs')
            rows.append(row)
        elif handoff.exists():
            raise RuntimeError('Completed handoff requires explicit adoption; do not replay the game')
        else:
            missing.append(planned)
    started = time.monotonic()
    collector = ProcessGameCollector(policy.model, workers=args.workers, inference_processes=2, inference_device='cpu') if missing else None
    stats = None
    try:
        if collector:
            await collector.start(version=0)
            def completed(row):
                write_once(directory / 'outcomes' / f'game-{row["index"]}.json', row)
                validate_eval_row(row, expected[row['index']])
                rows.append(row)
                if len(rows) % 20 == 0:
                    emit('evaluation', stage=stage, completed=len(rows), total=len(expected), seconds=time.monotonic() - started)
            jobs = [dict(index=r['index'], seed=r['seed'], game=r) for r in missing]
            for first in range(0, len(jobs), args.workers):
                await collector.run_schedule(jobs[first:first + args.workers], game_runner='standard_ppo', output=None,
                    diagnostics=str(directory / 'diagnostics'), game_timeout=20,
                    max_turns=50, max_decisions=6000, greedy=False,
                    opponent_policy_factory=HartfordBaseline,
                    completed_result_directory=str(directory / 'handoffs'), progress=completed)
            stats = collector.replicas.stats()
    finally:
        if collector:
            await collector.close()
    rows.sort(key=lambda r:r['index'])
    result = dict(overall=outcome_summary(rows),
        decks={d: outcome_summary([r for r in rows if r['learner_deck'] == d]) for d in DECKS},
        adjudications=dict(Counter(r.get('reason', 'unspecified') for r in rows if r.get('adjudicated'))),
        seconds=time.monotonic() - started, inference=stats, games=rows)
    path = directory / 'result.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['games'] != rows:
            raise ValueError('Existing evaluation result changed')
    else:
        write_once(path, result)
    emit('evaluation_complete', stage=stage, overall=result['overall'], adjudications=result['adjudications'])


def evaluate(args):
    policy = setup_model(args, 'cpu')
    asyncio.run(evaluate_stage(args, policy, 'initial'))
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    completion = json.loads((args.output / 'training-complete.json').read_text())
    target = args.output / 'imitation-final.keras'
    if sha256(target) != completion['artifacts'][str(target.resolve())]:
        raise ValueError('Final imitation model changed')
    final_policy = StandardPolicy.load(target)
    asyncio.run(evaluate_stage(args, final_policy, 'final'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('collect', 'admit', 'train', 'evaluate'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--games', type=int, default=2000)
    parser.add_argument('--eval-games', type=int, default=400)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=.0003)
    parser.add_argument('--seed', type=int, default=722611060000)
    parser.add_argument('--eval-seed', type=int, default=732611060000)
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.parent = args.parent.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if not 2 <= args.workers <= 48 or args.batch != 512 or args.learning_rate != .0003:
        raise ValueError('This bounded verification fixes workers2..48, batch512 and LR.0003')
    if args.smoke:
        args.games, args.eval_games, args.epochs = 20, 40, 1
    if (args.games, args.eval_games, args.epochs) != ((20, 40, 1) if args.smoke else (2000, 400, 5)):
        raise ValueError('This verification uses the fixed admitted counts')
    if sha256(args.parent) != args.parent_sha256:
        raise ValueError('Pinned parent changed')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'phase'}
    write_once(args.output / 'protocol.json', dict(version=VERSION, config=config, deck_ids=list(DECKS),
        supervised_optimizer='fresh Adam; actor only; critic untouched', temperature=1.,
        limits=dict(game_seconds=20, turns=50, decisions=6000),
        limitations=['Scripted baselines are not optimal experts.', 'Fixed final epoch; no heldout model selection.',
            'Teacher-state imitation metrics differ from learner-state performance.',
            'Small paired-seed evaluation measures these fixed checkpoints only.']))
    if (args.output / f'{args.phase}-failure.json').exists():
        raise RuntimeError('Previous phase failure requires review, not a blind rerun')
    try:
        globals()[args.phase](args)
    except BaseException:
        write_once(args.output / f'{args.phase}-failure.json', dict(error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
