"""Three pinned, resumable GAE(1, .99), Monte Carlo and parent comparisons.

Run on Raytracer under the production resource guard with --launch launch.json.
No training, baseline panels, automatic retries, or replacement of valid games.
"""
import argparse
import asyncio
import base64
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import time
import traceback


COMPARISONS = {
    'head-to-head': dict(seed=512611040000, focal='gae', opponent='control', game_index_base=0),
    'control-vs-parent': dict(seed=522611040000, focal='control', opponent='parent', game_index_base=10000),
    'gae-vs-parent': dict(seed=532611040000, focal='gae', opponent='parent', game_index_base=20000),
}
ORIGINAL_GAMES = 10000


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def value_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def protocol(launch, comparison='head-to-head'):
    if comparison not in COMPARISONS or set(launch.get('evaluations', {})) != set(COMPARISONS):
        raise ValueError('Exactly the three authorized endpoint comparisons are required')
    if launch.get('evaluation') != launch['evaluations']['head-to-head']:
        raise ValueError('Primary evaluation alias differs from head-to-head')
    outputs = [Path(v['output']).resolve() for v in launch['evaluations'].values()]
    if len(set(outputs)) != 3:
        raise ValueError('Endpoint outputs must be distinct')
    for name, expected in COMPARISONS.items():
        raw = launch['evaluations'][name]
        if raw.get('guard') != launch.get('guard'):
            raise ValueError('Endpoint must use the current production guard')
        fixed = dict(expected, games=10000, workers=48, runners=2,
                     inference_processes=2, opponent_inference_processes=2,
                     game_timeout=20, max_turns=50, max_decisions=6000)
        for key, value in fixed.items():
            if raw.get(key) != value:
                raise ValueError(f'Unexpected evaluation {name}/{key}: {raw.get(key)!r}')
    fixed = dict(launch['evaluations'][comparison])
    for key in ('script', 'output', 'guard'):
        fixed.pop(key, None)
    return dict(fixed, comparison=comparison, local_checkpoint=50,
                lineage_checkpoint=200, opponent_lineage_checkpoint=150 if fixed['opponent']=='parent' else 200,
                policy='sampled temperature 1', training=False,
                deck_catalog='hartford', games_per_ordered_matchup=100,
                input_format='sparse-identity-standard-v2')


def schedule(config, decks, opponent_sha256):
    decks = tuple(decks)
    if len(decks) != 10 or len(set(decks)) != 10:
        raise ValueError('The endpoint requires ten distinct Hartford decks')
    games = config.get('games', ORIGINAL_GAMES)
    games_per_cell = games // 100
    first_index = config['game_index_base']
    rows = []
    for cell, (deck, other) in enumerate(product(decks, repeat=2)):
        for repeat in range(games_per_cell):
            seat = repeat % 2
            seating = [other, other]
            seating[seat] = deck
            index = first_index + cell * games_per_cell + repeat
            rows.append(dict(index=index, seed=config['seed'] + index - first_index,
                pairing=sorted((deck, other), key=decks.index), decks=seating,
                learner_seat=seat, learner_deck=deck, opponent_deck=other,
                starting_player=f'P{(repeat // 2) % 2}', partition='evaluation',
                deck_catalog='hartford', behavior_version=200, opponent_version=config['opponent_lineage_checkpoint'],
                opponent_kind='frozen_neural', opponent_checkpoint_sha256=opponent_sha256))
    random.Random('hartford-identity-gae99-ab-v1').shuffle(rows)
    counts = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'],
                      r['starting_player']) for r in rows)
    if len(rows) != games or len(counts) != 400 or set(counts.values()) != {games_per_cell // 4}:
        raise AssertionError('Unbalanced endpoint schedule')
    return rows


def verify_files(files):
    for name, digest in files.items():
        if not Path(name).is_file() or sha(name) != digest:
            raise ValueError('Pinned artifact changed: ' + name)


def diagnostic_hashes(root, row):
    if not row.get('adjudicated'):
        return {}
    directory = Path(root).resolve() / 'diagnostics' / f"game-{row['index']:06d}"
    if (not row.get('diagnostics') or Path(row['diagnostics']).resolve() != directory
            or not (directory / 'adjudication.json').is_file()):
        raise ValueError('Adjudicated game is missing its original diagnostics')
    return {str(path.relative_to(directory)): sha(path) for path in sorted(directory.rglob('*'))
            if path.is_file()}


def validate_training_audit(value, launch, models):
    if (value.get('passed') is not True or value.get('games') != 100000
            or set(value.get('arms', {})) != {'control', 'gae'}):
        raise ValueError('Both completed training arms require one complete passing audit')
    for name in ('control', 'gae'):
        arm = value['arms'][name]
        if (arm.get('passed') is not True or arm.get('games') != 50000
                or arm.get('checkpoints') != 51
                or arm.get('partitions') != {'training': 40000, 'validation': 10000}
                or arm.get('evaluation_games') != 0
                or arm.get('output') != launch['arms'][name]['output']
                or arm.get('final_policy_sha256') != models[name]['sha256']):
            raise ValueError('Training audit does not match this completed branch: ' + name)


RECOVERY_AMENDMENT = 'completed-handoff-telemetry-verification-v1'


def validate_recovery(launch):
    """Verify the narrowly scoped verifier repair without repinning old results."""
    descriptor = launch.get('evaluation_recovery')
    if descriptor is None:
        return None
    if (not isinstance(descriptor, dict) or set(descriptor) != {'record', 'sha256'}
            or not Path(descriptor['record']).is_absolute()
            or sha(descriptor['record']) != descriptor['sha256']):
        raise ValueError('Evaluation recovery record is not pinned')
    record = read(descriptor['record'])
    if (record.get('schema') != 1 or record.get('amendment') != RECOVERY_AMENDMENT
            or record.get('training_project') != launch['project']):
        raise ValueError('Unexpected evaluation recovery amendment')
    origin = record.get('original_launch', {})
    if (set(origin) != {'path', 'sha256'} or not Path(origin['path']).is_absolute()
            or sha(origin['path']) != origin['sha256']):
        raise ValueError('Original evaluation launch archive changed')
    original = read(origin['path'])
    if original.get('evaluation_recovery'):
        raise ValueError('Repeated recovery adoption is not authorized')
    unchanged = ('project', 'source_hashes', 'preserved_files', 'engine', 'engine_files', 'environment',
        'arms', 'training_audit', 'parent_policy_sha256', 'parent_bundle_sha256',
        'collection_games', 'training_games', 'holdout_games', 'final_evaluation_games',
        'advantage_protocol')
    if any(launch.get(key) != original.get(key) for key in unchanged):
        raise ValueError('Evaluation recovery changed training, gameplay or parent provenance')
    preserved = record.get('preserved_files')
    ops = record.get('ops_files')
    if not isinstance(preserved, dict) or not preserved or not isinstance(ops, dict) or not ops:
        raise ValueError('Evaluation recovery requires preserved evidence and frozen operations')
    if any(not Path(path).is_absolute() for path in (*preserved, *ops)):
        raise ValueError('Evaluation recovery file pins must be absolute')
    verify_files(preserved)
    verify_files(ops)
    project = Path(launch['project']).resolve()
    for comparison in COMPARISONS:
        if (protocol(launch, comparison) != protocol(original, comparison)
                or launch['evaluations'][comparison]['output'] != original['evaluations'][comparison]['output']):
            raise ValueError('Evaluation recovery changed an endpoint schedule or output')
        evaluator = Path(launch['evaluations'][comparison]['script']).resolve()
        if str(evaluator) not in ops or evaluator.is_relative_to(project):
            raise ValueError('Recovered evaluator must be a separately pinned operations snapshot')
    history = record.get('historical_evaluations', {})
    if set(history) != {'control-vs-parent'}:
        raise ValueError('This repair only adopts the original complete control-versus-parent panel')
    panel = history['control-vs-parent']
    root = Path(original['evaluations']['control-vs-parent']['output']).resolve()
    for name in ('manifest', 'schedule'):
        path = root / (name + '.json')
        digest = panel.get(name + '_sha256')
        if (panel.get(name) != str(path) or preserved.get(str(path)) != digest or sha(path) != digest):
            raise ValueError('Original endpoint manifest or schedule changed')
    # The repair may finish publication/auditing; it must never replay a success.
    for directory in ('games', 'handoffs'):
        paths = sorted((root / directory).glob('*.json'))
        if len(paths) != 10000 or any(preserved.get(str(path)) != sha(path) for path in paths):
            raise ValueError('Recovery does not pin all 10,000 original ' + directory)
    failures = panel.get('resolved_failures')
    if not isinstance(failures, dict) or len(failures) != 1:
        raise ValueError('Exactly the known final-verification failure must remain recorded')
    for name, digest in failures.items():
        path = Path(name)
        if (path.parent.resolve() != root / 'failures' or not path.name.startswith('attempt-')
                or path.suffix != '.json' or preserved.get(str(path)) != digest or sha(path) != digest):
            raise ValueError('Resolved verification failure is not preserved exactly')
        failure = read(path)
        if (failure.get('status') != 'failed'
                or failure.get('error') != "ValueError('Published outcomes differ from original completed handoffs')"):
            raise ValueError('Recovery cannot resolve a gameplay failure or a different fault')
    return record


def resolved_failures(launch, comparison):
    record = validate_recovery(launch)
    if record is None:
        return {}
    return dict(record['historical_evaluations'].get(comparison, {}).get('resolved_failures', {}))


def _input_manifest(launch, comparison, *, evaluator_path):
    config = protocol(launch, comparison)
    project = Path(launch['project'])
    files = {str(project / name): digest for name, digest in launch['source_hashes'].items()}
    preserved = launch.get('preserved_files')
    if not isinstance(preserved, dict) or not preserved:
        raise ValueError('Original parent artifact hashes must be supplied in preserved_files')
    files.update(preserved)
    engine = launch['engine']
    engine_files = launch.get('engine_files', {})
    required_engine_files = {engine['library'], engine['build_manifest'],
                             launch['environment']['RUSTMAGE_LIBRARY']}
    if (not required_engine_files <= engine_files.keys()
            or engine_files[engine['library']] != engine['library_sha256']):
        raise ValueError('Explicit validated native library and build-manifest hashes are required')
    files.update(engine_files)
    files.setdefault(str(Path(evaluator_path).resolve()), sha(evaluator_path))
    models = {}
    for arm in ('control', 'gae'):
        root = Path(launch['arms'][arm]['output'])
        report = read(root / 'report.json')
        if (report.get('status') != 'complete' or report.get('completed_games') != 50000
                or len(report['rounds']) != 50 or report.get('evaluation_games', 0) != 0
                or report.get('evaluations') or not report['config'].get('skip_evaluations')):
            raise ValueError('Training arm is not complete and training-only: ' + arm)
        if set(report['checkpoints']) != set(map(str, range(51))):
            raise ValueError('Training checkpoint history is incomplete: ' + arm)
        for round_result in report['rounds']:
            # Preserve every training outcome as well as the checkpoint that consumed it.
            files[str(Path(round_result['games_file']))] = round_result['games_sha256']
        for number, pins in report['checkpoints'].items():
            for name, digest in pins.items():
                files[str(root / 'checkpoints' / f'round-{int(number):04d}' / name)] = digest
        for name in ('report.json', 'manifest.json', 'progress.json', 'checkpoints/latest.json'):
            files[str(root / name)] = sha(root / name)
        final = root / 'checkpoints/round-0050'
        models[arm] = dict(path=str(final / 'policy.keras'),
                          sha256=report['checkpoints']['50']['policy.keras'],
                          manifest_sha256=report['checkpoints']['50']['policy.manifest.json'])
    forks = [launch['arms'][name]['config']['fork'] for name in ('control', 'gae')]
    if forks[0] != forks[1]:
        raise ValueError('Both agents must share the exact pinned parent')
    parent = Path(forks[0]['parent_checkpoint'])
    for name, digest in forks[0]['parent_hashes'].items():
        files[str(parent / name)] = digest
    models['parent'] = dict(path=str(parent / 'policy.keras'),
        sha256=forks[0]['parent_hashes']['policy.keras'],
        manifest_sha256=forks[0]['parent_hashes']['policy.manifest.json'])
    if models['parent']['sha256'] != launch['parent_policy_sha256']:
        raise ValueError('Parent policy differs from the admitted starting checkpoint')
    training_audit = Path(launch.get('training_audit',
        str(Path(launch['arms']['control']['output']).parent / 'training-audit.json')))
    validate_training_audit(read(training_audit), launch, models)
    files[str(training_audit)] = sha(training_audit)
    verify_files(files)
    return dict(schema=1, config=config, models=models, files=files,
                engine=engine, training_audit=str(training_audit),
                training=False, comparison=comparison)


def input_manifest(launch, comparison='head-to-head'):
    record = validate_recovery(launch)
    historical = record and record['historical_evaluations'].get(comparison)
    if historical:
        from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
        original = read(record['original_launch']['path'])
        manifest = _input_manifest(original, comparison,
            evaluator_path=original['evaluations'][comparison]['script'])
        planned = schedule(manifest['config'], HARTFORD_DECKS,
                           manifest['models'][manifest['config']['opponent']]['sha256'])
        expected = dict(manifest, schedule_sha256=value_sha(planned))
        if read(historical['manifest']) != expected or read(historical['schedule']) != planned:
            raise ValueError('Historical endpoint differs from its original source/model/schedule pins')
        return manifest
    manifest = _input_manifest(launch, comparison, evaluator_path=__file__)
    if record:
        manifest['files'].update(record['preserved_files'])
        manifest['files'].update(record['ops_files'])
        descriptor = launch['evaluation_recovery']
        manifest['files'][descriptor['record']] = descriptor['sha256']
        manifest['evaluation_recovery'] = descriptor
        verify_files(manifest['files'])
    return manifest


def load_results(root, planned, *, allowed_failures=None):
    """Reject changed, duplicate, foreign or failed outcomes before resuming."""
    from patchwork_automaton.rl.hartford_evaluation import validate_row
    root = Path(root)
    allowed = {} if allowed_failures is None else dict(allowed_failures)
    failure_root = (root / 'failures').resolve()
    for name, digest in allowed.items():
        path = Path(name)
        if (not path.is_absolute() or path.parent.resolve() != failure_root
                or not path.name.startswith('attempt-') or path.suffix != '.json'
                or not path.is_file() or sha(path) != digest):
            raise ValueError('Resolved failure evidence is missing or changed')
        failure = read(path)
        if (failure.get('status') != 'failed'
                or failure.get('error') != "ValueError('Published outcomes differ from original completed handoffs')"):
            raise ValueError('Only the pinned post-completion verification failure is resolved')
    failures = sorted(p for p in (root / 'failures').glob('*.json') if str(p.resolve()) not in allowed)
    if failures:
        raise ValueError('Unresolved evaluation failures retained: ' + ', '.join(map(str, failures)))
    expected = {r['index']: r for r in planned}
    if len(expected) != len(planned):
        raise ValueError('Duplicate scheduled identity')
    rows = {}
    for path in sorted((root / 'games').glob('*.json')):
        envelope = read(path)
        if set(envelope) != {'row', 'sha256'} or value_sha(envelope['row']) != envelope['sha256']:
            raise ValueError('Durable outcome checksum mismatch: ' + str(path))
        row = envelope['row']
        index = row.get('index')
        if (type(index) is not int or index not in expected or index in rows
                or path.name != f'game-{index}.json'):
            raise ValueError('Foreign or duplicate durable evaluation outcome: ' + str(path))
        validate_row(row, expected[index], checkpoint_round=200)
        if row.get('adjudicated') and row.get('diagnostic_hashes') != diagnostic_hashes(root, row):
            raise ValueError('Adjudication diagnostics changed: ' + str(path))
        rows[index] = row
    return rows


def load_handoffs(root, planned):
    from patchwork_automaton.rl.hartford_evaluation import validate_row
    expected = {r['index']: r for r in planned}
    rows = {}
    for path in sorted((Path(root) / 'handoffs').glob('*.json')):
        envelope = read(path)
        if set(envelope) != {'row', 'sha256'} or value_sha(envelope['row']) != envelope['sha256']:
            raise ValueError('Completed handoff checksum differs')
        row = dict(envelope['row'], actions=None)
        index = row.get('index')
        if type(index) is not int or index not in expected or index in rows or path.name != f'game-{index}.json':
            raise ValueError('Foreign or duplicate completed handoff')
        validate_row(row, expected[index], checkpoint_round=200)
        if row.get('adjudicated'):
            row['diagnostic_hashes'] = diagnostic_hashes(root, row)
        rows[index] = row
    return rows


COLLECTOR_TELEMETRY = frozenset((
    'worker_cpu_seconds', 'worker_pid', 'worker_inference_seconds',
    'worker_inference_requests', 'opponent_inference_seconds', 'opponent_inference_requests'))


def validate_handoff_publication(published, handoff):
    """Compare every outcome field, allowing only the collector's later telemetry.

    standard_ppo persists the complete result before inference cleanup.
    standard_selfplay_processes._run_game then appends these six measurements.
    They remain in the published envelope and its checksum; no original field
    may be removed, changed, or silently excluded from the equality check.
    A handoff recovered before collector publication has no such telemetry.
    """
    if (not isinstance(published, dict) or not isinstance(handoff, dict)
            or any(key not in published or published[key] != value for key, value in handoff.items())):
        raise ValueError('Published outcome differs from its original completed handoff')
    extra = set(published) - set(handoff)
    if not extra:
        return
    if extra != COLLECTOR_TELEMETRY:
        raise ValueError('Unexpected or incomplete collector telemetry in published outcome')
    for key in ('worker_pid', 'worker_inference_requests', 'opponent_inference_requests'):
        value = published[key]
        if type(value) is not int or value < (1 if key == 'worker_pid' else 0):
            raise ValueError('Invalid collector telemetry: ' + key)
    for key in ('worker_cpu_seconds', 'worker_inference_seconds', 'opponent_inference_seconds'):
        value = published[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Invalid collector telemetry: ' + key)
    for key, source in (
            ('worker_inference_seconds', 'game_inference_seconds'),
            ('worker_inference_requests', 'game_inference_requests'),
            ('opponent_inference_seconds', 'opponent_game_inference_seconds'),
            ('opponent_inference_requests', 'opponent_game_inference_requests')):
        if source in handoff and published[key] != handoff[source]:
            raise ValueError('Collector telemetry differs from original game measurement: ' + key)


def verify_handoffs(root, planned, rows):
    handoffs = load_handoffs(root, planned)
    if set(handoffs) != set(rows):
        raise ValueError('Published outcomes and original handoffs have different identities')
    for index, handoff in handoffs.items():
        validate_handoff_publication(rows[index], handoff)


async def settle(awaitables):
    results = await asyncio.gather(*awaitables, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


async def run(launch, comparison='head-to-head'):
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.rl.hartford_evaluation import atomic_json, validate_row, summarize
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector

    manifest = input_manifest(launch, comparison)
    config = manifest['config']
    planned = schedule(config, HARTFORD_DECKS, manifest['models'][manifest['config']['opponent']]['sha256'])
    manifest['schedule_sha256'] = value_sha(planned)
    root = Path(launch['evaluations'][comparison]['output'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / 'manifest.json').exists():
            if read(root / 'manifest.json') != manifest or read(root / 'schedule.json') != planned:
                raise ValueError('Evaluation configuration, source, or schedule changed on resume')
        else:
            if any(p.name != 'run.lock' for p in root.iterdir()):
                raise ValueError('Nonempty evaluation output has no pinned manifest')
            atomic_json(root / 'schedule.json', planned)
            atomic_json(root / 'manifest.json', manifest)
        rows = load_results(root, planned, allowed_failures=resolved_failures(launch, comparison))
        expected = {r['index']: r for r in planned}
        handoffs = load_handoffs(root, planned)
        recovered = []
        for index, row in handoffs.items():
            if index in rows:
                validate_handoff_publication(rows[index], row)
            else:
                atomic_json(root / 'games' / f'game-{index}.json', dict(row=row, sha256=value_sha(row)))
                rows[index] = row
                recovered.append(index)
        if recovered:
            atomic_json(root / 'handoff-recovery' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'),
                dict(reused_completed_handoffs=sorted(recovered), games_replayed=0))
        remaining = [r for r in planned if r['index'] not in rows]
        if not remaining:
            verify_handoffs(root, planned, rows)
            verify_files(manifest['files'])
            validate_recovery(launch)
            summary = summarize([rows[i] for i in sorted(rows)], HARTFORD_DECKS)
            if (root / 'summary.json').exists():
                if read(root / 'summary.json')['summary'] != summary:
                    raise ValueError('Completed evaluation summary changed')
                print(json.dumps(dict(status='already_complete', games=len(rows))), flush=True)
                return
        started = time.monotonic()
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        attempt = dict(started_at=datetime.now(timezone.utc).isoformat(), reused_games=len(rows),
                       missing_games=len(remaining), status='running')
        atomic_json(root / 'attempts' / (stamp + '.json'), attempt)
        collectors = []
        original = None
        focal = opponent = None
        stats = []

        def persist(row):
            row = dict(row, actions=None)
            index = row.get('index')
            target = root / 'games' / f'game-{index}.json'
            if index in rows or index not in expected or target.exists():
                atomic_json(root / 'failures' / f'duplicate-{stamp}-{index}.json', row)
                raise ValueError('Duplicate or unexpected evaluation completion')
            try:
                validate_row(row, expected[index], checkpoint_round=200)
                if row.get('adjudicated'):
                    row['diagnostic_hashes'] = diagnostic_hashes(root, row)
            except BaseException:
                atomic_json(root / 'failures' / f'game-{index}.json', row)
                raise
            atomic_json(target, dict(row=row, sha256=value_sha(row)))
            rows[index] = row
            if len(rows) % 100 == 0 or len(rows) == config['games']:
                progress = dict(status='running', phase=comparison, completed=len(rows),
                                total=config['games'], elapsed_seconds=time.monotonic() - started)
                atomic_json(root / 'progress.json', progress)
                print(json.dumps(progress), flush=True)

        try:
            if remaining:
                configure_runtime('cpu', hide_gpu=True)
                loop = asyncio.get_running_loop()
                def tick():
                    if not loop.is_closed():
                        loop.call_later(.002, tick)
                loop.call_later(.002, tick)
                with device_scope('cpu'):
                    focal = StandardPolicy.load(manifest['models'][config['focal']]['path']).model
                    opponent = StandardPolicy.load(manifest['models'][config['opponent']]['path']).model
                if any(m.input_format != config['input_format'] for m in (focal, opponent)):
                    raise ValueError('Both endpoint models must retain the identity architecture')
                original = [weights_digest(m.get_weights()) for m in (focal, opponent)]
                collectors = [StandardSelfplayCollector(focal, opponent, workers=24,
                              inference_processes=1, opponent_inference_processes=1) for _ in range(2)]
                await settle(c.start(version=200, opponent_version=config['opponent_lineage_checkpoint']) for c in collectors)
                if any([c.policy_digest, c.opponent_digest] != original for c in collectors):
                    raise ValueError('Inference replicas differ from the endpoint checkpoints')
                jobs = [dict(index=r['index'], seed=r['seed'], game=r) for r in remaining]
                await settle(c.run_schedule(jobs[i::2], progress=persist, game_runner='standard_ppo',
                    version=200, opponent_version=config['opponent_lineage_checkpoint'],
                    opponent_sha256=manifest['models'][manifest['config']['opponent']]['sha256'], output=None,
                    diagnostics=root / 'diagnostics', completed_result_directory=root / 'handoffs', greedy=False, game_timeout=20,
                    max_turns=50, max_decisions=6000) for i, c in enumerate(collectors))
                stats = [c.stats() for c in collectors]
                if [weights_digest(m.get_weights()) for m in (focal, opponent)] != original:
                    raise ValueError('Evaluation mutated the endpoint model weights')
            if set(rows) != set(expected):
                raise ValueError('Missing evaluation outcomes')
            verify_handoffs(root, planned, rows)
            verify_files(manifest['files'])
            validate_recovery(launch)
            ordered = [rows[i] for i in sorted(rows)]
            result = dict(status='complete', training=False, games=len(rows),
                completed_at=datetime.now(timezone.utc).isoformat(), focal=config['focal'], opponent=config['opponent'],
                summary=summarize(ordered, HARTFORD_DECKS), rows_sha256=value_sha(ordered),
                manifest_sha256=sha(root / 'manifest.json'), stats=stats,
                all_source_models_and_training_artifacts_unchanged=True)
            atomic_json(root / 'summary.json', result)
            atomic_json(root / 'progress.json', dict(status='complete', phase='complete',
                        completed=len(rows), total=config['games'], finished_at=result['completed_at']))
            attempt.update(status='complete', new_games=len(rows) - attempt['reused_games'])
        except BaseException as error:
            attempt.update(status='failed', error=repr(error), traceback=traceback.format_exc())
            atomic_json(root / 'failures' / ('attempt-' + stamp + '.json'), attempt)
            raise
        finally:
            try:
                await settle(c.close() for c in collectors)
            finally:
                attempt.update(finished_at=datetime.now(timezone.utc).isoformat(),
                               elapsed_seconds=time.monotonic() - started)
                atomic_json(root / 'attempts' / (stamp + '.json'), attempt)


def audit(launch, comparison='head-to-head'):
    """Read-only final audit, after both training audits and a healthy guard exit."""
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.rl.hartford_evaluation import summarize
    manifest = input_manifest(launch, comparison)
    root = Path(launch['evaluations'][comparison]['output'])
    planned = schedule(manifest['config'], HARTFORD_DECKS, manifest['models'][manifest['config']['opponent']]['sha256'])
    manifest['schedule_sha256'] = value_sha(planned)
    if read(root / 'manifest.json') != manifest or read(root / 'schedule.json') != planned:
        raise ValueError('Final evaluation manifest or schedule differs from its pins')
    guard = read(Path(launch['evaluations'][comparison]['guard']) / 'guard-status.json')
    if (guard.get('status') != 'exited' or guard.get('guard_exit_code') != 0
            or guard.get('child_exit_code') != 0 or guard.get('exit_code') != 0):
        raise ValueError('Final evaluation guard has not exited successfully')
    if (guard['limits']['min_available_mib'] != 1536
            or guard['limits']['memory_grace_seconds'] != 5):
        raise ValueError('Final evaluation resource guard configuration changed')
    awake = guard.get('windows_awake', {})
    if awake.get('requested') and not awake.get('release', {}).get('graceful_release'):
        raise ValueError('Windows wakefulness helper did not release cleanly')
    pid = guard.get('child_pid')
    if pid and Path('/proc', str(pid), 'cmdline').exists():
        args = Path('/proc', str(pid), 'cmdline').read_bytes()
        if str(Path(__file__).resolve()).encode() in args:
            raise ValueError('Evaluation child is still active')
    with (root / 'run.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        rows_by_id = load_results(root, planned, allowed_failures=resolved_failures(launch, comparison))
        if set(rows_by_id) != {r['index'] for r in planned}:
            raise ValueError(f"Endpoint does not contain all {manifest['config']['games']:,} scheduled outcomes")
        rows = [rows_by_id[i] for i in sorted(rows_by_id)]
        verify_handoffs(root, planned, rows_by_id)
        result = read(root / 'summary.json')
        recomputed = summarize(rows, HARTFORD_DECKS)
        if (result.get('status') != 'complete' or result.get('training') is not False
                or result.get('focal') != manifest['config']['focal'] or result.get('opponent') != manifest['config']['opponent']
                or result.get('games') != manifest['config']['games'] or result['summary'] != recomputed
                or result['rows_sha256'] != value_sha(rows)
                or result['manifest_sha256'] != sha(root / 'manifest.json')):
            raise ValueError('Endpoint summary or outcome digest differs from the complete results')
        verify_files(manifest['files'])
        recovery = validate_recovery(launch)
    samples = [json.loads(line) for line in
               (Path(launch['evaluations'][comparison]['guard']) / 'host-memory-samples.jsonl').read_text().splitlines()]
    if not samples or max(r['low_memory_seconds'] for r in samples) >= 5:
        raise ValueError('Missing resource history or memory guard breach')
    payload = gzip.compress(canonical(rows), mtime=0)
    evidence = dict(passed=True, audited_at=datetime.now(timezone.utc).isoformat(), games=len(rows),
        scheduled_identities_verified=True, deck_seat_start_balance_verified=True,
        failed_games=0, training=False, guard_exit_code=0,
        adjudication_diagnostic_hashes_verified=True, original_completed_handoffs_verified=True,
        model_source_parent_hashes_verified=True, provenance_files_verified=len(manifest['files']),
        both_training_completion_audits_passed=True, summary_recomputed=True,
        games_gzip_sha256=hashlib.sha256(payload).hexdigest(),
        minimum_available_gib=min(r['available_memory_bytes'] for r in samples) / 1024 ** 3,
        limitation='One training run per recipe; comparisons measure strength against each other and their frozen parent, not training-seed variation or unseen-opponent generalization.')
    if recovery:
        evidence['evaluation_recovery'] = launch['evaluation_recovery']
        evidence['recovery_archive_and_operations_verified'] = True
        evidence['resolved_verification_failures'] = dict(
            recovery['historical_evaluations'].get(comparison, {}).get('resolved_failures', {}))
        evidence['recovery_summary'] = dict(amendment=recovery['amendment'],
            original_launch=recovery['original_launch'],
            historical_panel='control-vs-parent', historical_games_preserved=10000,
            reused_original_games=10000 if comparison == 'control-vs-parent' else 0,
            original_games_replayed=0, preserved_evidence_files=len(recovery['preserved_files']),
            frozen_operations=recovery['ops_files'],
            retained_original_failure=recovery['historical_evaluations']['control-vs-parent']['resolved_failures'])
    return dict(audit=evidence, result=result, manifest=manifest,
                games_gzip_b64=base64.b64encode(payload).decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--comparison', choices=tuple(COMPARISONS), default='head-to-head')
    args = parser.parse_args()
    launch = read(args.launch)
    if args.audit_only:
        print(json.dumps(audit(launch, args.comparison), allow_nan=False))
    else:
        asyncio.run(run(launch, args.comparison))


if __name__ == '__main__':
    main()
