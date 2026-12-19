"""Run and audit the three fixed endpoint panels for the Adam-state comparison."""
import argparse
import asyncio
import base64
from collections import Counter
from contextlib import ExitStack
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

from audit_training import read, sha, static_files, verify_files


COMPARISONS = {
    'head-to-head': dict(games=30000, seed=682611050000, focal='fresh', opponent='inherited', game_index_base=0),
    'inherited-vs-parent': dict(games=10000, seed=692611050000, focal='inherited', opponent='parent', game_index_base=30000),
    'fresh-vs-parent': dict(games=10000, seed=702611050000, focal='fresh', opponent='parent', game_index_base=40000),
}
LOCAL_CHECKPOINTS = {'inherited': 10, 'fresh': 10, 'parent': 50}
LINEAGE = {'inherited': 210, 'fresh': 210, 'parent': 200}
MODEL_ARCHITECTURE = 'compact-identity-standard-v2'
ENDPOINT_LIMITS = dict(workers=48, runners=2, inference_processes=2, opponent_inference_processes=2,
                       game_timeout=20, max_turns=50, max_decisions=6000)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def value_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def protocol(launch, comparison):
    if set(launch['evaluations']) != set(COMPARISONS):
        raise ValueError('Exactly the three precommitted panels are required')
    base = Path(launch['output'])
    for name, settings in COMPARISONS.items():
        panel = launch['evaluations'][name]
        expected = dict(settings, **ENDPOINT_LIMITS, guard=launch['guard'], output=str(base / name),
                        script=str(Path(launch['project']) / 'scripts/hartford-adam-ab/evaluate.py'))
        if panel != expected:
            raise ValueError(f'Endpoint protocol changed: {name}')
    config = dict(COMPARISONS[comparison], **ENDPOINT_LIMITS)
    return dict(config, comparison=comparison, local_checkpoint=LOCAL_CHECKPOINTS[config['focal']],
                lineage_checkpoint=LINEAGE[config['focal']], opponent_lineage_checkpoint=LINEAGE[config['opponent']],
                policy='sampled temperature 1', training=False, deck_catalog='hartford',
                games_per_ordered_matchup=config['games'] // 100, input_format='sparse-identity-standard-v2')


def schedule(config, decks, opponent_sha256):
    decks = tuple(decks)
    if len(set(decks)) != 10 or len(decks) != 10:
        raise ValueError('The endpoint requires ten distinct Hartford decks')
    per_cell = config['games_per_ordered_matchup']
    rows = []
    for cell, (focal, opponent) in enumerate(product(decks, repeat=2)):
        for slot in range(per_cell):
            seat = slot % 2
            seating = [opponent, opponent]
            seating[seat] = focal
            offset = cell * per_cell + slot
            rows.append(dict(index=config['game_index_base'] + offset, seed=config['seed'] + offset,
                             pairing=sorted((focal, opponent), key=decks.index), decks=seating,
                             learner_seat=seat, learner_deck=focal, opponent_deck=opponent,
                             starting_player=f'P{(slot // 2) % 2}', partition='evaluation', deck_catalog='hartford',
                             behavior_version=config['lineage_checkpoint'], opponent_version=config['opponent_lineage_checkpoint'],
                             opponent_kind='frozen_neural', opponent_checkpoint_sha256=opponent_sha256))
    counts = Counter((row['learner_deck'], row['opponent_deck'], row['learner_seat'], row['starting_player']) for row in rows)
    if len(rows) != config['games'] or len(counts) != 400 or set(counts.values()) != {per_cell // 4}:
        raise ValueError('Unbalanced endpoint schedule')
    random.Random(f"hartford-adam-ab:{config['seed']}").shuffle(rows)
    return rows


def validate_model(model, role):
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic

    if (type(model) is not CompactIdentityActorCritic or model.input_format != 'sparse-identity-standard-v2'
            or model.identity_width != 16 or model.use_identity is not True or model.use_rules is not False):
        raise ValueError(f'Endpoint model changed architecture: {role}')


def diagnostic_hashes(root, row):
    if not row.get('adjudicated'):
        return {}
    directory = Path(root).resolve() / 'diagnostics' / f"game-{row['index']:06d}"
    if Path(row.get('diagnostics', '')).resolve() != directory or not (directory / 'adjudication.json').is_file():
        raise ValueError('Adjudicated outcome is missing its original diagnostics')
    return {str(path.relative_to(directory)): sha(path) for path in sorted(directory.rglob('*')) if path.is_file()}


def input_manifest(launch, comparison):
    from audit_training import validate_matched_configs

    config = protocol(launch, comparison)
    validate_matched_configs(launch)
    files = static_files(launch)
    remote_launch = Path(launch['remote_launch'])
    files[str(remote_launch)] = sha(remote_launch)
    audit_path = Path(launch['training_audit'])
    audit = read(audit_path)
    if audit.get('passed') is not True or audit.get('games') != 100000 or set(audit['arms']) != {'inherited', 'fresh'}:
        raise ValueError('Both training arms must pass their completion audits')
    files[str(audit_path)] = sha(audit_path)
    models = {}
    for name, arm in launch['arms'].items():
        root = Path(arm['output'])
        final = LOCAL_CHECKPOINTS[name]
        report = read(root / 'report.json')
        evidence = audit['arms'][name]
        if (report['status'] != 'complete' or report['completed_games'] != 50000 or report['config'] != arm['config']
                or len(report['rounds']) != final or report['lineage_checkpoint'] != LINEAGE[name]
                or report['total_exposure_games'] != 450000
                or report['evaluation_games'] != 0 or report['evaluations']
                or evidence.get('passed') is not True or evidence['games'] != 50000
                or evidence['checkpoints'] != final + 1 or evidence['output'] != str(root)
                or evidence['partitions'] != {'training': 40000, 'validation': 10000}
                or evidence['adam_state'] != name or evidence['optimizer_steps_continuous'] is not True
                or evidence['total_exposure_games'] != 450000
                or evidence['adam_state_transfer'] != read(root / 'adam-state-transfer.json')
                or evidence['final_policy_sha256'] != report['checkpoints'][str(final)]['policy.keras']):
            raise ValueError(f'Endpoint branch differs from its completion audit: {name}')
        for row in report['rounds']:
            files[row['games_file']] = row['games_sha256']
        for number, hashes in report['checkpoints'].items():
            for filename, digest in hashes.items():
                files[str(root / 'checkpoints' / f'round-{int(number):04d}' / filename)] = digest
        for filename in ('report.json', 'manifest.json', 'progress.json', 'checkpoints/latest.json', 'fork-provenance.json', 'adam-state-transfer.json'):
            files[str(root / filename)] = sha(root / filename)
        model_path = root / 'checkpoints' / f'round-{final:04d}' / 'policy.keras'
        models[name] = dict(path=str(model_path), sha256=files[str(model_path)],
                            manifest_sha256=files[str(model_path.with_suffix('.manifest.json'))],
                            architecture=MODEL_ARCHITECTURE)
    fork = launch['arms']['inherited']['config']['fork']
    parent = Path(fork['parent_checkpoint'])
    if fork['parent_hashes']['policy.keras'] != launch['parent_policy_sha256']:
        raise ValueError('Starting policy changed')
    for filename, digest in fork['parent_hashes'].items():
        files[str(parent / filename)] = digest
    models['parent'] = dict(path=str(parent / 'policy.keras'), sha256=fork['parent_hashes']['policy.keras'],
                            manifest_sha256=fork['parent_hashes']['policy.manifest.json'], architecture=MODEL_ARCHITECTURE)
    verify_files(files)
    return dict(schema=1, config=config, models=models, files=files, engine=launch['engine'],
                training_audit=str(audit_path), training=False, comparison=comparison)


def load_results(root, planned):
    """Reject changed, duplicate, foreign or failed outcomes before resuming."""
    from patchwork_automaton.rl.hartford_evaluation import validate_row
    root = Path(root)
    failures = sorted((root / 'failures').glob('*.json'))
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
        validate_row(row, expected[index], checkpoint_round=expected[index]['behavior_version'])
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
        validate_row(row, expected[index], checkpoint_round=expected[index]['behavior_version'])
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
        rows = load_results(root, planned)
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
                validate_row(row, expected[index], checkpoint_round=expected[index]['behavior_version'])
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
                validate_model(focal, config['focal'])
                validate_model(opponent, config['opponent'])
                original = [weights_digest(m.get_weights()) for m in (focal, opponent)]
                collectors = [StandardSelfplayCollector(focal, opponent, workers=24,
                              inference_processes=1, opponent_inference_processes=1) for _ in range(2)]
                await settle(c.start(version=config['lineage_checkpoint'], opponent_version=config['opponent_lineage_checkpoint']) for c in collectors)
                if any([c.policy_digest, c.opponent_digest] != original for c in collectors):
                    raise ValueError('Inference replicas differ from the endpoint checkpoints')
                jobs = [dict(index=r['index'], seed=r['seed'], game=r) for r in remaining]
                await settle(c.run_schedule(jobs[i::2], progress=persist, game_runner='standard_ppo',
                    version=config['lineage_checkpoint'], opponent_version=config['opponent_lineage_checkpoint'],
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


def validate_completed_panel(launch, comparison):
    """Revalidate one completed panel without requiring the suite to be finished."""
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.rl.hartford_evaluation import summarize
    manifest = input_manifest(launch, comparison)
    root = Path(launch['evaluations'][comparison]['output'])
    planned = schedule(manifest['config'], HARTFORD_DECKS, manifest['models'][manifest['config']['opponent']]['sha256'])
    manifest['schedule_sha256'] = value_sha(planned)
    if read(root / 'manifest.json') != manifest or read(root / 'schedule.json') != planned:
        raise ValueError('Final evaluation manifest or schedule differs from its pins')
    with (root / 'run.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        rows_by_id = load_results(root, planned)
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
    return manifest, rows, result


def validate_guard(launch):
    """Check the argv digest separately from the preserved formatted JSON file."""
    root = Path(launch['guard'])
    guard = read(root / 'guard-status.json')
    if (guard.get('status') != 'exited' or guard.get('guard_exit_code') != 0
            or guard.get('child_exit_code') != 0 or guard.get('exit_code') != 0):
        raise ValueError('Final evaluation guard has not exited successfully')
    command_file = Path(launch['control']) / 'command.json'
    command = read(command_file)
    if (guard.get('command_file') != str(command_file.resolve())
            or guard.get('command') != command or command != launch['command_argv']
            or guard.get('command_sha256') != value_sha(command)
            or sha(command_file) != launch['preserved_files'][str(command_file)]
            or guard['limits'] != dict(min_available_mib=1536, memory_grace_seconds=5,
                                        check_seconds=2, terminate_grace_seconds=15)
            or guard['cwd'] != str(Path(launch['project']).resolve())
            or guard.get('cleanup_errors') or guard.get('attempts') != 1):
        raise ValueError('Final evaluation resource guard configuration changed')
    awake = guard.get('windows_awake', {})
    if (awake.get('requested') is not True or awake.get('ready') is not True
            or not awake.get('release', {}).get('graceful_release')):
        raise ValueError('Windows wakefulness helper did not release cleanly')
    group = guard.get('process_group')
    if type(group) is not int or group <= 0:
        raise ValueError('Missing owned suite process group')
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        pass
    else:
        raise ValueError('The original suite process group is still present')
    samples = [json.loads(line) for line in
               (root / 'host-memory-samples.jsonl').read_text().splitlines()]
    keys = ('low_memory_seconds', 'elapsed_seconds', 'available_memory_bytes', 'process_group_rss_bytes')
    if (not samples or any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0
                           for row in samples for key in keys)
            or any(b['elapsed_seconds'] <= a['elapsed_seconds'] for a, b in zip(samples, samples[1:]))
            or max(row['low_memory_seconds'] for row in samples) >= 5
            or not math.isfinite(guard['elapsed_seconds']) or guard['elapsed_seconds'] < samples[-1]['elapsed_seconds']):
        raise ValueError('Missing resource history or memory guard breach')
    return guard, dict(
        command_sha256=guard['command_sha256'], command_file_sha256=sha(command_file),
        guard_status_sha256=sha(root / 'guard-status.json'),
        host_memory_samples_sha256=sha(root / 'host-memory-samples.jsonl'),
        elapsed_seconds=guard['elapsed_seconds'], resource_samples=len(samples),
        minimum_available_gib=min(row['available_memory_bytes'] for row in samples) / 1024 ** 3,
        peak_process_group_rss_bytes=max(row['process_group_rss_bytes'] for row in samples),
        process_group_absent=True, windows_awake_released=True)


def audit(launch, comparison='head-to-head'):
    """Read-only final audit, after both training audits and a healthy guard exit."""
    guard, resources = validate_guard(launch)
    with ExitStack() as locks:
        paths = [Path(launch['output']) / 'orchestrator.lock']
        paths.extend(Path(arm['output']) / 'run.lock' for arm in launch['arms'].values())
        for path in paths:
            stream = locks.enter_context(path.open('r'))
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest, rows, result = validate_completed_panel(launch, comparison)
    attempt_paths = sorted((Path(launch['evaluations'][comparison]['output']) / 'attempts').glob('*.json'))
    attempts = [read(path) for path in attempt_paths]
    if (not attempts or any(row['reused_games'] + row['missing_games'] != len(rows)
                            or ('elapsed_seconds' in row and (not math.isfinite(row['elapsed_seconds'])
                                                             or row['elapsed_seconds'] < 0)) for row in attempts)):
        raise ValueError('Invalid endpoint attempt cost history')
    payload = gzip.compress(canonical(rows), mtime=0)
    evidence = dict(passed=True, audited_at=datetime.now(timezone.utc).isoformat(), games=len(rows),
        scheduled_identities_verified=True, deck_seat_start_balance_verified=True,
        failed_games=0, training=False, guard_exit_code=0,
        adjudication_diagnostic_hashes_verified=True, original_completed_handoffs_verified=True,
        model_source_parent_hashes_verified=True, provenance_files_verified=len(manifest['files']),
        both_training_completion_audits_passed=True, summary_recomputed=True,
        games_gzip_sha256=hashlib.sha256(payload).hexdigest(),
        minimum_available_gib=resources['minimum_available_gib'], resources=resources,
        guard_command_verification={key: resources[key] for key in ('command_sha256', 'command_file_sha256')},
        evaluation_recorded_attempt_seconds=sum(row.get('elapsed_seconds', 0.) for row in attempts),
        attempts_without_finished_timing=sum('elapsed_seconds' not in row for row in attempts),
        attempt_files_sha256={str(path): sha(path) for path in attempt_paths},
        evaluation_worker_cpu_seconds=sum(row.get('worker_cpu_seconds', 0.) for row in rows),
        limitation='One training run per Adam state; intervals describe game sampling for these checkpoints, not training-seed variation or unseen-opponent generalization.')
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
