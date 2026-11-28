"""Read the curriculum experiment's published receipts without importing its training stack."""
from __future__ import annotations

from ast import literal_eval
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import time

PARTS = ('training', 'validation', 'test')
LABELS = dict(imitation='Imitation checkpoint', curriculum='Procedural curriculum',
              packing='Native replay and encoding', supervised='Supervised pre-training', ppo='Reinforcement learning')
STAGE_IDS = dict(imitation_and_replay='imitation', pilot_curriculum='curriculum', full_curriculum='curriculum',
                 native_replay_and_packing='packing', supervised_pretraining='supervised',
                 reward_coverage_and_50k_ppo='ppo')
STALE_SECONDS = 15 * 60


def timestamp(seconds):
    if not isinstance(seconds, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
    except (ValueError, OverflowError, OSError):
        return None


def modified(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def latest(*values):
    return max((v for v in values if v is not None), default=None)


def total(values):
    values = list(values)
    return sum(values) if values and all(isinstance(v, int) for v in values) else None


def project(data, kind):
    if kind == 'packed':
        shards = data['shards']
        return dict(shards=len(shards), atomic_labels=sum(s['samples'] for s in shards),
                    parents=len({p for s in shards for p in s['parents']}) + sum(data['parents_without_labels'].values()),
                    source_manifest_sha256=data.get('source_manifest_sha256'))
    if kind == 'counts':
        counts = Counter()
        for key, value in data['independent_parents_by_family_partition'].items():
            counts[key.rsplit('/', 1)[1]] += value
        return {p: counts[p] for p in PARTS}
    if kind == 'schedule':
        return {row['index']: row for row in data}
    if kind == 'rounds':
        return {int(r['round']): r['cohorts'] for r in data['rounds']}
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=40)
def cached_read(path, modified_ns, size, kind):
    # Large immutable files get reduced at first read. In particular, the reward report can
    # be hundreds of MB: its writer deliberately puts the entire totals object at the front.
    if kind == 'reward_totals':
        with path.open('rb') as stream:
            prefix = stream.read(64 * 1024).decode('utf-8', errors='ignore')
        match = re.search(r'^  "totals":\s*', prefix, re.M)
        if match:
            return json.JSONDecoder().raw_decode(prefix[match.end():])[0]
        return {}
    if size > 16 * 1024 * 1024:
        return {}
    return project(json.loads(path.read_bytes()), kind)


def read(path, kind='object'):
    try:
        stat = path.stat()
        return cached_read(path, stat.st_mtime_ns, stat.st_size, kind)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def log_tail(path):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 65536))
            return stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ''


def service_state(unit):
    if not unit:
        return None
    try:
        result = subprocess.run(['systemctl', '--user', 'show', '--property=LoadState,ActiveState',
                                 '--', unit], timeout=1.5, capture_output=True, text=True)
        attrs = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        if not result.returncode and attrs.get('LoadState') == 'loaded':
            return attrs.get('ActiveState')
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def phase_count(label, completed, target, unit):
    return dict(label=label, completed=completed, total=target, unit=unit)


def curriculum(root, protocol, phase, started):
    full = root / 'data/full'
    manifest = read(full / 'manifest.json')
    counts = read(full / 'coverage.json', 'counts') if manifest else {}
    date = modified(full / 'manifest.json') if manifest else None
    families = len(manifest['challenge']['families']) if manifest.get('challenge', {}).get('families') else protocol.get('families')
    quotas = manifest.get('challenge', {}).get('quotas', {})
    targets = {}
    for part in PARTS:
        per_family = quotas.get(part, protocol.get(('full_training' if part == 'training' else part) + '_per_family'))
        targets[part] = families * per_family if isinstance(families, int) and isinstance(per_family, int) else None
    if not manifest and phase in ('pilot_curriculum', 'full_curriculum'):
        # The coordinator logs its own read-transaction totals. Avoid opening the live WAL.
        log = root / 'pipeline.log'
        if modified(log) and modified(log) >= (started or 0):
            matches = re.findall(r'^' + phase.split('_')[0] + r' admitted (\{[^\n}]+\});', log_tail(log), re.M)
            if matches:
                try:
                    latest_counts = literal_eval(matches[-1])
                    counts = {p: latest_counts.get(p, 0) for p in PARTS}
                    date = modified(log)
                except (ValueError, SyntaxError):
                    pass
    raw = read(root / 'dashboard/diversity.json')
    pinned = bool(manifest.get('records_sha256') and raw.get('source_records_sha256') == manifest['records_sha256'])
    keys = ('decision_cards', 'combat_cards', 'train_packages', 'test_packages')
    result = dict(counts={p: counts.get(p) for p in PARTS}, targets=targets, families=families,
                  parents=manifest.get('independent_parents', total(counts.values())),
                  diversity={key: raw.get(key) if pinned else None for key in keys},
                  updated_at=timestamp(date))
    return result, date, bool(manifest)


@lru_cache(maxsize=512)
def _array_rows(path, modified_ns):
    # Only read the small header of the sample_weight.npy vector. The writer publishes
    # row metadata last, so callers can omit the one shard still being assembled.
    try:
        with path.open('rb') as stream:
            magic = stream.read(8)
            if magic[:6] != b'\x93NUMPY' or magic[6] not in (1, 2, 3):
                return None
            size = int.from_bytes(stream.read(2 if magic[6] == 1 else 4), 'little')
            if size > 4096:
                return None
            return int(literal_eval(stream.read(size).decode('ascii'))['shape'][0])
    except (OSError, ValueError, SyntaxError, KeyError, IndexError):
        return None


def packing(root, parent_target, active, started):
    path = root / 'packed/dataset.json'
    done = read(path, 'packed')
    date = modified(path) if done else None
    parents, shards, labels = (done.get(key) for key in ('parents', 'shards', 'atomic_labels'))
    if active and not done:
        # Ignore abandoned temporary outputs from earlier supervised restarts.
        outputs = [p for p in root.glob('.tactical-*/output') if (modified(p.parent) or 0) >= (started or 0) - 1]
        directory = max(outputs, key=lambda p: modified(p.parent) or 0, default=None)
        if directory is not None:
            sizes = []
            # The packer atomically renames this tree when the final receipt lands.
            try:
                candidates = list(directory.iterdir())
            except FileNotFoundError:
                candidates = []
            for shard in candidates:
                if not re.fullmatch(r'(training|validation|test)-\d{5}', shard.name):
                    continue
                meta = shard / 'row-metadata.jsonl'
                if not meta.is_file():
                    continue
                weights = shard / 'sample_weight.npy'
                try:
                    sizes.append(_array_rows(weights, weights.stat().st_mtime_ns))
                except OSError:
                    continue
                date = latest(date, modified(meta))
            shards, labels = len(sizes), total(sizes) if sizes else 0
            log = root / 'pipeline.log'
            if (modified(log) or 0) >= (started or 0):
                tail = log_tail(log).split('CalledProcessError:')[-1]
                matches = re.findall(r'^Native replay and encoding verified for ([\d,]+) of ([\d,]+) parents$', tail, re.M)
                if matches:
                    parents, parent_target = [int(x.replace(',', '')) for x in matches[-1]]
                    date = latest(date, modified(log))
    return (dict(parents=parents, parents_total=parent_target, shards=shards, atomic_labels=labels,
                 updated_at=timestamp(date)), date, bool(done))


def metric(entry):
    if not entry:
        return None
    replay, tactical = entry.get('replay', {}), entry.get('tactical', {})
    return dict(update=entry.get('update'), sha256=entry.get('model_sha256'),
                replay_ce=replay.get('cross_entropy'), replay_top1=replay.get('top1'),
                tactical_macro=tactical.get('family_macro'), general_macro=tactical.get('general_macro'),
                combo_macro=tactical.get('combo_macro'))


def supervised(root, protocol):
    path = root / 'supervised'
    recipe = read(path / 'protocol.json')
    select = read(path / 'selection.json')
    target = recipe.get('updates', protocol.get('max_updates'))
    baseline, arms = metric(select.get('baseline')), {}
    date = modified(path / 'selection.json') if select else None
    for name in ('replay-only', 'mixed'):
        directory = path / name
        prog = read(directory / 'progress.json')
        result = read(directory / 'result.json') or read(directory / 'bounded-state.json')
        if not baseline:
            baseline = metric(result.get('baseline'))
        history = [metric(check) for check in result.get('history', [])]
        updates = latest(prog.get('update'), result.get('updates'), result.get('last_update'))
        updated = latest(*(modified(directory / file) for file in ('progress.json', 'bounded-state.json', 'result.json')))
        arms[name] = dict(updates=updates, target=prog.get('target', target), loss=prog.get('loss'),
                          auxiliary_loss=prog.get('auxiliary_loss'), checkpoints=history, updated_at=timestamp(updated))
        date = latest(date, updated)
    selected = metric(select.get('winner')) if select.get('status') == 'selected' else None
    if selected:
        selected.update(checkpoint=select.get('checkpoint'), gain_over_imitation=select.get('tactical_gain_over_imitation'),
                        gain_over_control=select.get('tactical_gain_over_control'))
    return (dict(updates_target=target, arms=arms, baseline=baseline, selected=selected,
                 matched_control=metric(select.get('matched_control')), selection_status=select.get('status'),
                 reason=select.get('reason'), tactical_loss_fraction=recipe.get('tactical_loss_fraction', protocol.get('tactical_loss_weight')),
                 updated_at=timestamp(date)), date)


def diagnostic_wave(path):
    progress = read(path / 'progress.json')
    report = read(path / 'report.json')
    protocol = read(path / 'protocol.json')
    date = latest(modified(path / 'progress.json'), modified(path / 'report.json'), modified(path / 'protocol.json'))
    count = report.get('games', progress.get('completed'))
    target = protocol.get('games', progress.get('total', report.get('games')))
    return dict(completed=count, total=target, updated_at=timestamp(date)), date


def diagnostics(path):
    primary, date = diagnostic_wave(path / 'primary')
    waves = {}
    for directory in sorted(path.glob('*-[0-9][0-9][0-9]')):
        if directory.name.startswith(('frozen-', 'guided-')):
            wave, updated = diagnostic_wave(directory)
            waves[directory.name] = wave
            date = latest(date, updated)
    secondary = dict(completed=total(x['completed'] for x in waves.values()),
                     total=total(x['total'] for x in waves.values()))
    receipts = sorted(path.glob('report-[0-9][0-9][0-9]/coverage.json'))
    coverage = {}
    if receipts:
        coverage = read(receipts[-1], 'reward_totals')
        date = latest(date, modified(receipts[-1]))
    return dict(primary=primary, secondary=secondary, waves=waves,
                coverage={k: coverage.get(k) for k in ('families', 'variants', 'rule_demonstrated_families',
                          'rule_demonstrated_variants', 'verified_variants', 'guided_only_variants')}), date


def result_ids(directory):
    try:
        with os.scandir(directory) as entries:
            return {int(m[1]) for entry in entries if (m := re.fullmatch(r'game-(\d+)\.json', entry.name))}
    except OSError:
        return None


def record_latest_skip(skips, row, number, bucket, seen):
    if not skips['latest'] or seen > skips['latest']['observed_unix']:
        skips['latest'] = dict(round=number, index=row['index'], bucket=bucket, reason=row['skip_reason'],
                               observed_unix=seen)


def skip_receipts(directory, number, bucket, skips, control_sha=None, *, count=True):
    skipped = directory / 'skipped'
    ids = result_ids(skipped) or set()
    if not ids:
        return set()
    schedule = read(directory / 'schedule.json', 'schedule')
    valid = set()
    for index in ids:
        path = skipped / f'game-{index:06d}.json'
        row = read(path)
        deal = schedule.get(index)
        if (not deal or row.get('status') != 'skipped' or not isinstance(row.get('skip_reason'), str)
                or any(row.get(k) != deal.get(k) for k in ('index', 'seed', 'partition'))
                or (control_sha and (deal.get('opponent_checkpoint_sha256') != control_sha
                                     or row.get('opponent_checkpoint_sha256') != control_sha))):
            continue
        part = bucket or deal['partition']
        if part not in skips['buckets']:
            continue
        valid.add(index)
        if count:
            skips['buckets'][part] += 1
            skips['reasons'][row['skip_reason']] += 1
        record_latest_skip(skips, row, number, part, modified(path) or 0)
    return valid


def frozen_games(directory, number, bucket, skips, control_sha=None):
    report = read(directory / 'summary.json')
    if report and control_sha and report.get('opponent_checkpoint_sha256') != control_sha:
        return None, None
    # The evaluator verifies the complete schedule before publishing its summary.
    # Use its totals on completion, including when per-game receipts were archived.
    summarized = control_sha and report.get('skipped') is not None and report.get('overall', {}).get('games') is not None
    if summarized:
        skips['buckets'][bucket] += report['skipped']
        skips['reasons'].update(report.get('skip_reasons', {}))
    verified = skip_receipts(directory, number, bucket, skips, control_sha, count=not summarized) if control_sha else set()
    if report.get('overall', {}).get('games') is not None:
        return report.get('scheduled', report['overall']['games'] + len(verified)), modified(directory / 'summary.json')
    ids = result_ids(directory / 'results')
    return (len((ids or set()) | verified) if ids is not None or verified else None), latest(
        modified(directory / 'results'), modified(directory / 'skipped'))


def evaluation_score(directory, pool, number, control_sha):
    report = read(directory / 'versus-control' / pool / f'round-{number:04d}.json')
    if (not control_sha or report.get('opponent_sha256') != control_sha or report.get('pool') != pool
            or report.get('round') != number or report.get('opponent_name') != 'Control'):
        return None
    fields = ('scheduled', 'natural', 'skipped', 'wins', 'losses', 'draws', 'incomplete', 'natural_score', 'natural_score_ci95')
    return dict(pool=pool, round=number, **{group: {k: report[group].get(k) for k in fields}
                for group in ('overall', 'combo_learner') if isinstance(report.get(group), dict)})


def ppo(root, protocol, recipe=None):
    directory = root / 'rl'
    runner = read(root / 'rl-progress.json')
    phase = runner.get('phase')
    audited = read(root / 'rl-protocol.json')
    config = audited.get('config', {})
    end = read(root / 'rl-completion.json')
    rounds = read(directory / 'report.json', 'rounds')
    inner = read(directory / 'progress.json')
    diagnostic, date = ({}, None) if recipe is not None else diagnostics(root / 'rl-diagnostics')
    date = latest(date, modified(root / 'rl-progress.json'), modified(root / 'rl-completion.json'),
                  modified(directory / 'report.json'), modified(directory / 'progress.json'))
    # This runner always executes 50 rounds, and freezes the same held-back panel at 10, 25, 50.
    # Before it publishes the detailed RL protocol, only expose that plan for its real 50k recipe.
    fixed = tuple(protocol.get(k) for k in ('rl_training_games', 'rl_mirror_games', 'rl_endpoint_games')) == (40000, 9000, 1000)
    rounds_total = config.get('rounds', 50 if fixed else None)
    milestones = audited.get('frozen_measurements', (10, 25, 50) if fixed else ())
    active_round = runner.get('round') or (inner.get('round') if phase == 'failed' else None)
    current = max(rounds, default=0) if runner or rounds else None
    tallies = Counter()
    skips = dict(buckets=dict.fromkeys(('training', 'validation', 'monitoring', 'endpoint', 'supplemental'), 0),
                 reasons=Counter(), latest=None)
    for number, cohort in rounds.items():
        tallies.update(cohort['partitions'])
        if recipe and cohort.get('skipped'):
            # The committed cohort already counts every scheduled attempt, including skips.
            for partition, count in cohort.get('skipped_partitions', {}).items():
                if partition in ('training', 'validation'):
                    skips['buckets'][partition] += count
            skips['reasons'].update(cohort.get('skip_reasons', {}))
            # Keep counts single-sourced in the report. Read the newest durable receipt
            # separately, since a generation of the trainer can prune rollout artifacts.
            archive = read(directory / 'rounds' / f'round-{number:04d}' / 'skipped.json')
            live = directory / 'rollouts' / f'round-{number:04d}'
            for row in archive.get('games', []):
                if (row.get('status') != 'skipped' or not isinstance(row.get('index'), int)
                        or row.get('partition') not in ('training', 'validation') or not row.get('skip_reason')):
                    continue
                path = live / 'skipped' / f"game-{row['index']:06d}.json"
                seen = modified(path) or modified(directory / 'rounds' / f'round-{number:04d}' / 'skipped.json') or 0
                record_latest_skip(skips, row, number, row['partition'], seen)
    # report.json counts only committed rounds. During rollout, count each atomically
    # published result once and look up its actual partition in the pinned deal schedule.
    partial = None
    if (phase == 'training' or (phase == 'failed' and runner.get('stage') == 'training')) and active_round and active_round not in rounds:
        game_dir = directory / 'rollouts' / f'round-{active_round:04d}'
        schedule = read(game_dir / 'schedule.json', 'schedule')
        ids = result_ids(game_dir / 'results')
        verified = skip_receipts(game_dir, active_round, None, skips) if recipe else set()
        if schedule and (ids is not None or verified):
            classified = Counter(schedule[index]['partition'] for index in ((ids or set()) | verified)
                                 if index in schedule)
            tallies.update(classified)
            partial = phase_count('Collecting round games', sum(classified.values()), len(schedule),
                                  'games attempted' if recipe else 'games')
            date = latest(date, modified(game_dir / 'results'), modified(game_dir / 'skipped'))
    monitoring, endpoint = None, None
    current_eval = None
    evaluations = []
    for number in milestones:
        weighted = directory / 'frozen-opponent' / f'round-{number:04d}'
        n, updated = frozen_games(weighted, number, 'endpoint' if number == rounds_total else 'monitoring',
                                  skips, recipe.get('control_sha256') if recipe else None)
        if recipe:
            score = evaluation_score(directory, 'weighted', number, recipe.get('control_sha256'))
            if score:
                evaluations.append(score)
        date = latest(date, updated)
        if number == rounds_total:
            endpoint = n
        elif n is not None:
            monitoring = (monitoring or 0) + n
        if phase == 'frozen_evaluation' and number == active_round:
            current_eval = phase_count('Frozen-opponent evaluation', n, protocol.get('rl_endpoint_games'), 'games')
    hartford = None
    hartford_total = audited.get('frozen_evaluation_games', {}).get('hartford')
    if recipe is not None and rounds_total:
        supplemental = directory / 'hartford-opponent' / f'round-{rounds_total:04d}'
        hartford, updated = frozen_games(supplemental, rounds_total, 'supplemental', skips, recipe.get('control_sha256'))
        date = latest(date, updated)
        score = evaluation_score(directory, 'hartford', rounds_total, recipe.get('control_sha256'))
        if score:
            evaluations.append(score)
        if phase == 'hartford_evaluation':
            current_eval = phase_count('10-deck evaluation against Control', hartford, hartford_total, 'games')
        elif current_eval:
            current_eval['label'] = 'Weighted evaluation against Control'
    # If an established round loses its report, its prior population is unknown.
    before_rounds = (isinstance(phase, str) and phase.startswith('diagnostic_')) or active_round == 1
    before_rounds = before_rounds or phase in ('preflight', 'training_preflight')
    known = bool(rounds or before_rounds)
    train = tallies['training'] if known else None
    holdout = tallies['validation'] if known else None
    if runner and phase != 'failed':
        monitoring = monitoring if monitoring is not None else 0
        endpoint = endpoint if endpoint is not None else 0
    if end.get('success'):
        train = end.get('scheduled_training_games', train)
        holdout = end.get('mirror_holdouts', holdout)
        endpoint = end.get('reserved_games', endpoint)
        monitoring = end.get('monitoring_replays', monitoring)
        current = end.get('completed_rounds', current)
        hartford = end.get('secondary_hartford_games', hartford)
    if runner and recipe and hartford is None and phase != 'failed':
        hartford = 0
    active = None
    if recipe is not None and phase in (None, 'preflight', 'training_preflight'):
        active = phase_count('Universal PPO preflight', None, None, '')
    if diagnostic and phase == 'diagnostic_primary':
        info = diagnostic['primary']
        active = phase_count('Primary reward diagnostic', info['completed'], info['total'], 'games')
    if diagnostic and phase == 'diagnostic_supplement' and isinstance(runner.get('wave'), int):
        wave = ('guided' if runner.get('guided') else 'frozen') + f"-{runner['wave']:03d}"
        info = diagnostic['waves'].get(wave, {})
        active = phase_count('Supplemental reward diagnostic', info.get('completed'), info.get('total'), 'games')
    if diagnostic and phase == 'diagnostic_report':
        coverage = diagnostic['coverage']
        active = phase_count('Reward coverage report', coverage['rule_demonstrated_variants'], coverage['variants'], 'variants')
    if phase == 'training':
        if inner.get('round') == active_round and inner.get('phase') not in (None, 'collection', 'pilot_complete', 'complete'):
            active = phase_count(inner['phase'].replace('_', ' ').capitalize(), None, None, '')
        else:
            active = partial or phase_count('PPO training rounds', current, rounds_total, 'rounds')
    if current_eval:
        active = current_eval
    result = dict(phase=phase, round=active_round, rounds_total=rounds_total, completed_rounds=current,
                  training_games=train, training_games_total=audited.get('training_games', protocol.get('rl_training_games')),
                  holdout_games=holdout, holdout_games_total=audited.get('mirror_holdout_games', protocol.get('rl_mirror_games')),
                  endpoint_games=endpoint, endpoint_games_total=audited.get('final_holdout_games', protocol.get('rl_endpoint_games')),
                  monitoring_games=monitoring, monitoring_games_total=audited.get('monitoring_replays', 2000 if fixed else None),
                  hartford_games=hartford, hartford_games_total=hartford_total,
                  evaluations=evaluations, skipped=skips if recipe else None, recipe=recipe, diagnostics=diagnostic,
                  updated_at=timestamp(date), error=runner.get('error'))
    return result, date, active, bool(end.get('success'))


def snapshot(root: Path, unit: str) -> dict:
    root = Path(root)
    now = time.time()
    protocol = read(root / 'pipeline-protocol.json')
    selector_path = root / 'rl-control.json'
    redirected = selector_path.is_file()
    selected_plan = read(selector_path) if redirected else {}
    recipe = None
    # Once activated, the replacement owns all RL stages, even before it publishes
    # its first progress file. Preserve the original corpus and supervised receipts.
    if redirected:
        recipe = {key: selected_plan.get(key) for key in (
            'reward', 'control', 'control_sha256', 'initial_policy_sha256', 'scorer_sha256',
            'weights', 'diagnostic_sha256', 'activation_semantics_sha256')}
        recipe.update(control='Control', control_round=50)
        ppo_root = root / 'universal-ppo'
        unit = selected_plan.get('unit') or ''
        pipeline = {}
        status_file = selector_path
    else:
        ppo_root = root
        status_file = root / 'pipeline-status.json'
        pipeline = read(status_file)
    original_phase = pipeline.get('stage')
    stage_id = STAGE_IDS.get(original_phase)
    started = pipeline.get('started_unix')
    curriculum_data, curriculum_at, generated = curriculum(root, protocol, original_phase, started)
    packed, packed_at, encoded = packing(root, curriculum_data['parents'] if generated else total(curriculum_data['targets'].values()),
                                          stage_id == 'packing', started)
    learning, learning_at = supervised(root, protocol)
    rl, rl_at, rl_phase_progress, finished = ppo(ppo_root, protocol, recipe)
    if redirected:
        stage_id = 'ppo'
        original_phase = 'preflight'
        if selected_plan.get('rl_directory') != 'universal-ppo' or recipe.get('reward') != 'universal':
            pipeline = dict(status='failed', error='The active RL control receipt has an invalid run directory or reward.')
        elif finished:
            pipeline = dict(status='complete')
        elif rl['phase']:
            pipeline = dict(status='running')
        else:
            pipeline = dict(status='pending')
    selected = learning['selected']
    service = service_state(unit)
    if pipeline.get('status') == 'complete':
        stage_id = 'ppo'
    if not stage_id:
        stage_id = next((sid for sid, present in [('ppo', rl['phase']), ('supervised', learning_at),
                          ('packing', packed_at), ('curriculum', curriculum_at), ('imitation', protocol)] if present), None)
    phase = (rl['phase'] if stage_id == 'ppo' else original_phase) or original_phase
    current_index = list(LABELS).index(stage_id) if stage_id else -1
    passed = dict(imitation=bool(protocol), curriculum=generated, packing=encoded, supervised=bool(selected), ppo=finished)
    stamps = dict(imitation=modified(root / 'pipeline-protocol.json'), curriculum=curriculum_at,
                  packing=packed_at, supervised=learning_at, ppo=rl_at)
    stages = []
    updates = [arm['updates'] for arm in learning['arms'].values()]
    budgets = [arm['target'] for arm in learning['arms'].values()]
    budgets_total = total(budgets)
    counts = dict(imitation=(1 if protocol else None, 1, 'checkpoint'),
                  curriculum=(curriculum_data['parents'], total(curriculum_data['targets'].values()), 'parents'),
                  packing=(packed['parents'], packed['parents_total'], 'parents'),
                  supervised=(sum(u or 0 for u in updates) if any(u is not None for u in updates) else None, budgets_total, 'updates'),
                  ppo=(total(rl[k] for k in ('training_games', 'holdout_games', 'endpoint_games')),
                       total(rl[k] for k in ('training_games_total', 'holdout_games_total', 'endpoint_games_total')), 'games'))
    pipeline_at = latest(pipeline.get('updated_unix'), started, modified(status_file))
    last_event = latest(pipeline_at, *stamps.values())
    error = None
    is_failed = (pipeline.get('status') in ('blocked', 'failed') or
                 (stage_id == 'supervised' and learning['selection_status'] == 'blocked') or
                 (stage_id == 'ppo' and rl['phase'] == 'failed') or (service == 'failed' and not finished))
    if is_failed:
        error = (rl['error'] if stage_id == 'ppo' else None) or learning['reason'] or pipeline.get('error') or 'The experiment service failed.'
    terminal = finished and pipeline.get('status') == 'complete'
    stale = bool(stage_id and not terminal and not is_failed and
                 ((service == 'inactive' and pipeline.get('status') != 'pending') or (last_event and now - last_event > STALE_SECONDS)))
    state = ('failed' if is_failed else 'completed' if terminal else 'stale' if stale else
             'running' if pipeline.get('status') == 'running' or service in ('active', 'activating') else
             'pending' if pipeline.get('status') == 'pending' else 'unknown')
    phase_progress = None
    details = dict(imitation='Archived policy and replay admission', curriculum='Native-verified independent positions',
                   packing='Native policy-menu replay and action encoding', supervised='Matched replay-only and mixed updates',
                   ppo='Training, mirror holdouts and final endpoint')
    events = []
    for index, (sid, label) in enumerate(LABELS.items()):
        if sid == stage_id and state in ('failed', 'stale'):
            status = state
        elif passed[sid]:
            status = 'completed'
        elif sid == stage_id:
            status = state
        elif current_index == -1 or index < current_index:
            status = 'unknown'
        else:
            status = 'pending'
        n, goal, unit_label = counts[sid]
        at = stamps[sid] or (pipeline_at if sid == stage_id else None)
        stages.append(dict(id=sid, label=label, status=status, completed=n, total=goal, unit=unit_label,
                           updated_at=timestamp(at), detail=details[sid]))
        if passed[sid] and stamps[sid]:
            events.append(dict(at=timestamp(stamps[sid]), stage=sid, message=label + ' completed'))
        if sid == stage_id:
            phase_progress = phase_count(label, n, goal, unit_label)
    if stage_id == 'ppo' and rl_phase_progress:
        phase_progress = rl_phase_progress
    if stage_id == 'supervised' and not selected:
        arm_name = 'mixed' if learning['arms']['mixed']['updates'] is not None else 'replay-only'
        arm = learning['arms'][arm_name]
        phase_progress = phase_count(arm_name.capitalize() + ' supervised updates', arm['updates'], arm['target'], 'updates')
    if stage_id == 'curriculum' and original_phase == 'pilot_curriculum':
        vals = [protocol.get(k) for k in ('pilot_training_per_family', 'validation_per_family', 'test_per_family')]
        per_family = total(vals)
        goal = per_family * protocol['families'] if per_family is not None and isinstance(protocol.get('families'), int) else None
        phase_progress = phase_count('Pilot curriculum', curriculum_data['parents'], goal, 'parents')
    if stage_id and not terminal:
        message = error or (phase_progress or {}).get('label') or LABELS[stage_id]
        if phase_progress and phase_progress['completed'] is not None and not error:
            message += ' · {:,} {}'.format(phase_progress['completed'], phase_progress['unit'])
        events.append(dict(at=timestamp(last_event), stage=stage_id, message=message))
    events = sorted((e for e in events if e['at']), key=lambda e: e['at'], reverse=True)
    return dict(observed_at=timestamp(now), latest_event_at=timestamp(last_event),
                run=dict(name='Experiment F' if redirected else root.name, directory=root.name,
                         stage=stage_id, phase=phase, status=state, unit=unit or None,
                         service_state=service, error=error, stale=stale, updated_at=timestamp(last_event),
                         phase_progress=phase_progress),
                stages=stages, curriculum=curriculum_data, packing=packed, supervised=learning, ppo=rl, events=events)
