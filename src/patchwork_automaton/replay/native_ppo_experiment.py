"""Explicit admission, schedules and receipts for native-v4 PPO fine-tuning.

This is a new experiment protocol, not an extension of the older identity
checkpoint-100 fork. Original captures, caches and parent checkpoints are read
only. Censored games retain their scheduled partition and outcome receipt but
never acquire an invented terminal training target.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil

from ..baselines.standard_decks import HARTFORD_DECKS
from ..rl.hartford_ab import training_schedule, HISTORICAL_VERSIONS
from ..rl.hartford_evaluation import atomic_json, sha256


PROTOCOL = 'arena-native-v4-ppo-finetune-v1'
CHECKPOINT_FILES = ('policy.keras', 'policy.manifest.json', 'optimizer.npz',
                    'critic-optimizer.npz', 'state.json')


def read(path):
    return json.loads(Path(path).read_text())


def pin_json(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Immutable experiment receipt differs: {path}')
    else:
        atomic_json(path, value)


def hashes(directory):
    return {name: sha256(Path(directory) / name) for name in CHECKPOINT_FILES}


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def verify_historical(value):
    if set(value) != {str(n) for n in HISTORICAL_VERSIONS}:
        raise ValueError('Historical opponents must be exactly identity 25, 50 and 75')
    for version, row in value.items():
        path = Path(row['path'])
        if hashes(path) != row['hashes']:
            raise ValueError(f'Historical opponent {version} changed')
        if read(path / 'policy.manifest.json').get('representation') != 'sparse-identity-standard-v2':
            raise ValueError('Historical opponents must retain their original identity codec')
        if read(path / 'state.json').get('round') != int(version) - 1000:
            raise ValueError('Historical checkpoint round differs from its scheduled identity')
    return value


def configuration(args, historical):
    from .historical_identity_runtime import contract as historical_contract
    smoke = bool(getattr(args, 'smoke', False))
    if (args.rounds != (1 if smoke else 50) or args.warmup_games != (40 if smoke else 2000) or args.temperature != .5
            or args.reserve_gib < 100 or args.game_timeout != 60):
        raise ValueError('This protocol requires 50 rounds, 2,000 warmup games, T=0.5, '
                         '60-second games and at least 100 GiB reserve')
    if (type(args.seed) is not int or not 0 <= args.seed < 2**63 - 102_000
            or type(args.weight_seed) is not int or not 0 <= args.weight_seed < 2**32
            or args.workers < 2 or args.input_mib < 1
            or not math.isfinite(args.update_timeout) or args.update_timeout <= 0):
        raise ValueError('Invalid seeds or execution resource settings')
    parent = Path(args.parent).resolve()
    if sha256(parent) != args.parent_sha256:
        raise ValueError('Parent checkpoint hash differs')
    manifest = read(parent.with_suffix('.manifest.json'))
    if manifest.get('representation') != 'arena-hartford-sparse-v4':
        raise ValueError('Native PPO requires a current native-v4 parent')
    return dict(protocol=PROTOCOL, smoke=smoke, algorithm='ppo', architecture='arena-hartford-sparse-v4',
        parent=str(parent), parent_sha256=args.parent_sha256,
        parent_manifest_sha256=sha256(parent.with_suffix('.manifest.json')),
        feature_fingerprint=manifest['fingerprint'], seed=args.seed, weight_seed=args.weight_seed,
        policy_temperature=.5, action_selection='sampled', opponent_recipe='diverse',
        historical_runtime_projection='identity-runtime213-v1',
        historical_runtime_contract=historical_contract(),
        historical_limitations='Frozen identity vocabulary; runtime213 aliases project to legacy meanings. '
            'Every legal candidate retained; unrepresentable large domains fail explicitly.',
        historical_opponents=historical, rounds=1 if smoke else 50, games_per_round=40 if smoke else 1000,
        warmup_games=40 if smoke else 2000, warmup_seed=args.seed + 100_000,
        warmup_epochs=3, warmup_batch_size=256,
        training_games_per_round=32 if smoke else 800, validation_games_per_round=8 if smoke else 200,
        training_decks=list(HARTFORD_DECKS), actor_width=32, critic_width=32, identity_width=16,
        learning_rate=.0001, value_learning_rate=.0003, train_batch=512,
        ppo_epochs=2, ppo_clip=.2, entropy_weight=.01,
        target_kl=.02, max_state_kl=.5, advantage_scale_floor=1.,
        advantage_baseline='critic', advantage_estimator='monte-carlo',
        value_max_steps=157, critic_update_scope='all', critic_unroll=1,
        concurrent_updates=False, compact_input_mib=args.input_mib,
        checkpoint_selection='fixed_round_1_smoke' if smoke else 'fixed_round_50', diagnostic_gate_round=1 if smoke else 10,
        censored_training_policy='retain_attempts_exclude_all_adjudicated_terminal_targets',
        max_turns=50, max_decisions=6000, game_timeout=60,
        reserve_gib=args.reserve_gib, workers=args.workers, update_timeout=args.update_timeout,
        warmup_actor='frozen_parent', warmup_critic_selection='lowest_whole_game_holdout_mse',
        actor_optimizer_initialization='fresh_zero', critic_optimizer_initialization='fresh_then_warmup',
        learner_device=args.device)


def planned(config, number, *, warmup=False):
    if not 1 <= number <= (max(1, config['warmup_games'] // 1000) if warmup else config['rounds']):
        raise ValueError('Round lies outside the frozen protocol')
    result = training_schedule(tuple(HARTFORD_DECKS), round_id=number,
        seed=config['warmup_seed'] if warmup else config['seed'], recipe='diverse')
    if warmup:
        for row in result:
            row['behavior_version'] = 0
            if row.get('opponent_version') == number - 1:
                row['opponent_version'] = 0
    if config.get('smoke'):
        selected = []
        for partition, amounts in (('training', (16, 3, 3, 3, 7)),
                                   ('validation', (4, 1, 1, 1, 1))):
            for opponent, count in zip((0, 1025, 1050, 1075, None), amounts):
                candidates = sorted((row for row in result
                    if row['partition'] == partition and row['opponent_version'] == opponent),
                    key=lambda row: row['index'])
                # Spread deterministic selections across the available deck cells.
                selected.extend(candidates[i * len(candidates) // count] for i in range(count))
        result = sorted(selected, key=lambda row: row['index'])
    return result


def learning_rows(rows, temperature):
    """Preserve attempts separately; attach provenance to usable terminal files."""
    selected = []
    for row in rows:
        if row.get('adjudicated') or row.get('status') not in ('win', 'loss', 'draw'):
            continue
        trajectories = [dict(t, game_id=row['seed'], policy_temperature=temperature,
                             adjudicated=False) for t in row['trajectories']]
        selected.append(dict(row, trajectories=trajectories))
    return selected


def cohort_counts(rows):
    return dict(attempted_games=len(rows),
        natural_terminal_games=sum(not row.get('adjudicated', False) for row in rows),
        adjudications=dict(Counter(row.get('reason', 'unknown') for row in rows if row.get('adjudicated'))),
        outcomes_player_zero=dict(Counter(row['status'] for row in rows)),
        learner_wins=sum(row.get('winner_seat') == row['learner_seat'] for row in rows
                         if row['status'] != 'draw'),
        learner_losses=sum(row.get('winner_seat') != row['learner_seat'] for row in rows
                           if row['status'] != 'draw'),
        draws=sum(row['status'] == 'draw' for row in rows),
        partitions=dict(Counter(row['partition'] for row in rows)))


def reserve(path, gib):
    free = shutil.disk_usage(path).free
    if free < gib * 1024**3:
        raise RuntimeError(f'Available disk space {free / 1024**3:.1f} GiB is below {gib} GiB reserve')
    return free


def assert_complete_checkpoint(path, expected=None):
    actual = hashes(path)
    if expected is not None and actual != expected:
        raise ValueError(f'Committed checkpoint changed: {path}')
    return actual


def restore_report(report, root, config):
    """Reconcile atomic directory publication before mutable report publication."""
    root = Path(root)
    directories = sorted(p for p in root.glob('round-[0-9][0-9][0-9][0-9]') if p.is_dir())
    if not directories:
        if report['checkpoints'] or report['rounds']:
            raise ValueError('Missing committed checkpoint history')
        return None
    numbers = [int(path.name.split('-')[1]) for path in directories]
    if numbers != list(range(numbers[-1] + 1)) or numbers[-1] > config['rounds']:
        raise ValueError('Noncontiguous native PPO checkpoints')
    known = set(report['checkpoints'])
    if known - {str(n) for n in numbers}:
        raise ValueError('Report names absent checkpoints')
    by_round = {row['round']: row for row in report['rounds']}
    if len(by_round) != len(report['rounds']) or set(by_round) - set(numbers[1:]):
        raise ValueError('Invalid round report history')
    for number, path in zip(numbers, directories):
        actual = assert_complete_checkpoint(path, report['checkpoints'].get(str(number)))
        state = read(path / 'state.json')
        if state.get('round') != number or state.get('config') != config:
            raise ValueError('Checkpoint configuration differs')
        report['checkpoints'][str(number)] = actual
        if number:
            result = state['round_result']
            if result['round'] != number or sha256(result['games_file']) != result['games_sha256']:
                raise ValueError('Committed outcome receipt changed')
            if sha256(result['schedule_file']) != result['schedule_sha256']:
                raise ValueError('Committed schedule receipt changed')
            for name, expected in result['handoff_hashes'].items():
                if Path(name).name != name or sha256(Path(result['handoff_directory']) / name) != expected:
                    raise ValueError('Committed handoff receipt changed')
            if number in by_round and by_round[number] != result:
                raise ValueError('Round result differs from atomic checkpoint')
            by_round[number] = result
        else:
            report['warmup'] = state['warmup']
            if sha256(report['warmup']['games_file']) != report['warmup']['games_sha256']:
                raise ValueError('Warmup outcome receipt changed')
            output = Path(report['warmup']['games_file']).parents[1]
            for relative, expected in report['warmup'].get('handoff_hashes', {}).items():
                path = output / relative
                if not path.resolve().is_relative_to(output.resolve()) or sha256(path) != expected:
                    raise ValueError('Warmup handoff receipt changed')
    report['rounds'] = [by_round[number] for number in numbers[1:]]
    atomic_json(root / 'latest.json', dict(checkpoint=directories[-1].name))
    report['completed_games'] = numbers[-1] * config['games_per_round']
    return numbers[-1]


def diagnostic_gate(report):
    """An engineering/learning gate, never a benchmark checkpoint selection."""
    gate = report['config']['diagnostic_gate_round']
    rounds = report['rounds'][:gate]
    if len(rounds) != gate:
        raise ValueError('Ten complete rounds are required for the diagnostic gate')
    # Optimizer iteration counters are cumulative, so use their endpoint as the
    # authoritative evidence of accepted actor updates.
    actor_steps = rounds[-1]['actor_optimizer_steps']
    if actor_steps <= 0:
        raise RuntimeError('Ten-round pilot admitted no actor optimizer updates')
    return dict(success=True, round=gate, accepted_actor_optimizer_steps=actor_steps,
        criterion='finite_state_and_nonzero_accepted_actor_updates',
        benchmark_used_for_selection=False,
        warmup=report['warmup']['selection'],
        last_validation=rounds[-1]['validation'],
        training_outcomes=[row['cohorts'] for row in rounds])
