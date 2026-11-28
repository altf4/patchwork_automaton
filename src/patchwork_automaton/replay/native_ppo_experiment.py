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
import os
from pathlib import Path
import shutil

from ..baselines.standard_decks import HARTFORD_DECKS
from ..rl.hartford_ab import training_schedule, HISTORICAL_VERSIONS
from ..rl import hartford_schedule
from ..rl.hartford_evaluation import atomic_json, sha256
from . import runtime_213, runtime_227


PROTOCOL = 'arena-native-v4-ppo-finetune-v1'
STAGED_PROTOCOL = 'arena-staged-v6-current-selfplay-ppo-v1'
OUTCOME_PROTOCOL = 'arena-staged-v6-terminal-selfplay-ppo-v1'
INTERMEDIATE_PROTOCOL = 'arena-staged-v6-intermediate-selfplay-ppo-v1'
DECKLIST_PROTOCOL = 'hartford-decklist-visibility-ppo-v1'
GAME_OUTCOME_PROTOCOLS = (OUTCOME_PROTOCOL, INTERMEDIATE_PROTOCOL, DECKLIST_PROTOCOL)
STAGED_PROTOCOLS = (STAGED_PROTOCOL, *GAME_OUTCOME_PROTOCOLS)
# Pins from the schema-227 PR 687 benchmark and the v6 live encoder release.
STAGED_RUNTIME_HASHES = dict(
    library_sha256='39c5743b718f19456518b4a049cb3ed98b83f9410013ed33e740347fb9cc54f1',
    binding_sha256='aef1f2976546a9da3ad32e3433a42aa5a5f3552403de9d58cb02d5de82255b28',
    schema_sha256='b56797986dcb891ef0072c12ebc457b38e63b1e6d61be1547b04b88431df9465',
    encoder_library_sha256='3e69441807c398db404e12ce2a1143e80a7ac7bb0ec1e6198cc2280500c387a6')
OUTCOME_RUNTIME_HASHES = dict(STAGED_RUNTIME_HASHES,
    library_sha256='a593b413bd5fcbcabd415f9d85a07f9965d6e48e99e013b8ded0dbe539ae5dd0',
    binding_sha256='41230d216d245dea9e442123939948a48efd5906d1ab8f4451fdda2803627baa')
DIRECT_OUTCOME_RUNTIME_HASHES = dict(OUTCOME_RUNTIME_HASHES,
    library_sha256='45a85e4454ea901b77040582db589528580c2386b2db61cb3e5b71c7e80fed15',
    binding_sha256='b9fdb2ad4515ca74734d05f1ba697ad9ebaf7ffea7ff277bee9fe898976a2178',
    encoder_library_sha256='98380aaa10b31e7ef24043363c5ef9e4f621fdf82e5fa8e12c2903ee8f13c44e')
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
    staged = getattr(args, 'protocol', 'legacy-v4') == 'staged-selfplay'
    arm = getattr(args, 'intermediate_rewards', None)
    if arm is not None and (arm not in ('archetype', 'control') or getattr(args, 'outcome_only', False)):
        raise ValueError('Select one intermediate-reward arm or outcome-only training')
    outcome_only = getattr(args, 'outcome_only', False) or arm is not None
    continuation = getattr(args, 'continue_from', None)
    if continuation is not None and (not staged or smoke):
        raise ValueError('Continuation requires a formal staged self-play run')
    backup_weight = getattr(args, 'backup_weight', None)
    if outcome_only and (not staged or continuation is not None or backup_weight is not None):
        raise ValueError('Outcome-only training requires a fresh staged run without a backup coefficient')
    visibility = getattr(args, 'decklist_plan', None)
    if visibility and (not staged or not outcome_only or arm or smoke or continuation or not historical):
        raise ValueError('Decklist PPO requires its registered staged outcome protocol and historical opponents')
    if staged and historical and not visibility:
        raise ValueError('The staged self-play protocol requires two copies of the current v6 policy')
    if not staged and backup_weight is not None:
        raise ValueError('--backup-weight applies to the staged self-play protocol')
    if visibility:
        valid_size = args.rounds == visibility['rounds'] and args.warmup_games == 0
    elif outcome_only:
        valid_size = args.rounds == (2 if smoke else 50) and args.warmup_games == 0
    elif smoke:
        valid_size = args.rounds == 1 and args.warmup_games == 40
    elif staged:
        # Checkpoint and recovery directories use zero-padded four-digit round identifiers.
        valid_warmup = (args.warmup_games == 0 if continuation is not None else
                        args.warmup_games >= 1000 and args.warmup_games % 1000 == 0)
        valid_size = 1 <= args.rounds <= 9999 and valid_warmup
    else:
        valid_size = args.rounds == 50 and args.warmup_games == 2000
    min_reserve = 0 if visibility else (2 if arm and smoke else 100)
    if (not valid_size or args.temperature != .5 or args.reserve_gib < min_reserve or args.game_timeout != 60):
        if outcome_only:
            raise ValueError('Outcome-only training requires 50 rounds (two for smoke), zero extra warmup games, '
                             f'temperature 0.5, 60-second games and at least {min_reserve} GiB reserve')
        if staged:
            raise ValueError('Expected positive rounds, zero warmup for continuation or complete 1,000-game warmup cohorts (or 1/40 smoke), '
                             f'temperature 0.5, 60-second games and at least {min_reserve} GiB reserve')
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
    if staged:
        from .hartford_native_features import NativeEncoder, VERSION
        if (manifest.get('representation') != VERSION or not isinstance(manifest.get('cards'), list)
                or manifest.get('staged_runtime', {}).get('schema') != runtime_227.RUNTIME_SCHEMA
                or manifest != json.loads(json.dumps(NativeEncoder(manifest['cards']).manifest()))):
            raise ValueError('Expected an exact live schema-227 Hartford v6 policy manifest')
        if not outcome_only:
            backup_weight = .1 if backup_weight is None else backup_weight
            if not math.isfinite(backup_weight) or backup_weight <= 0:
                raise ValueError('The backup coefficient must be finite and positive')
    elif manifest.get('representation') != 'arena-hartford-sparse-v4':
        raise ValueError('Native PPO requires a current native-v4 parent')
    result = dict(protocol=PROTOCOL, smoke=smoke, algorithm='ppo', architecture=manifest['representation'],
        parent=str(parent), parent_sha256=args.parent_sha256,
        parent_manifest_sha256=sha256(parent.with_suffix('.manifest.json')),
        feature_fingerprint=manifest['fingerprint'], seed=args.seed, weight_seed=args.weight_seed,
        policy_temperature=.5, action_selection='sampled', opponent_recipe='diverse',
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
    if outcome_only:
        result.update(protocol=OUTCOME_PROTOCOL, opponent_recipe='current_selfplay',
                      rounds=args.rounds, warmup_games=0, critic_warmup_round=1,
                      warmup_actor='frozen_parent', warmup_critic_selection='first_round_training_only',
                      holdout_rounds=args.rounds if smoke else 45,
                      reserved_endpoint_games=0 if smoke else 1000,
                      checkpoint_selection=f"fixed_round_{args.rounds}" + ('_smoke' if smoke else ''),
                      diagnostic_gate_round=2 if smoke else 10,
                      rewards=dict(win=1., loss=-1., draw=0.), prune_rolled_back=False,
                      staged_failure_budget=5, combat_declaration_guard=True, payment_reset_limit=3,
                      auto_spell_payment=True, proposal_affordability=True,
                      inference_processes=2, opponent_inference_processes=2, record_inference_stats=True,
                      runtime_revision=runtime_227.RUNTIME_REVISION, runtime_schema=runtime_227.RUNTIME_SCHEMA)
        if arm is not None:
            from .intermediate_rewards import POTENTIAL_SCALE, DECK_ARCHETYPES
            if set(DECK_ARCHETYPES) != set(HARTFORD_DECKS):
                raise ValueError('Reward specification must cover every registered Hartford deck')
            result.update(protocol=INTERMEDIATE_PROTOCOL, intermediate_rewards=arm,
                          deck_archetypes=DECK_ARCHETYPES.copy(), potential_scale=POTENTIAL_SCALE,
                          advantage_estimator='gae', gae_lambda=.95, advantage_gamma=1.,
                          critic_target='terminal_outcome_minus_centered_potential')
        if args.device == 'gpu':
            result.update(measurement_batch_size=4096, admission_batch_size=4096, critic_group_size=8)
    elif staged:
        warmup_seed = args.seed + max(100000, 1000 * args.rounds)
        hartford_schedule.training_seed_bounds(rounds=max(1, args.warmup_games // 1000), seed=warmup_seed)
        result.update(protocol=STAGED_PROTOCOL, opponent_recipe='current_selfplay',
                      rounds=args.rounds, warmup_games=args.warmup_games, warmup_seed=warmup_seed,
                      checkpoint_selection=f'fixed_round_{args.rounds}' + ('_smoke' if smoke else ''),
                      diagnostic_gate_round=min(args.rounds, 10), backup_weight=backup_weight,
                      prune_rolled_back=True, staged_failure_budget=5, combat_declaration_guard=True,
                      inference_processes=2, opponent_inference_processes=2, record_inference_stats=True,
                      runtime_revision=runtime_227.RUNTIME_REVISION, runtime_schema=runtime_227.RUNTIME_SCHEMA)
        if continuation is not None:
            result.update(warmup_actor='not_run_continuation', warmup_critic_selection='not_run_continuation',
                          actor_optimizer_initialization='restored_checkpoint',
                          critic_optimizer_initialization='restored_checkpoint')
    else:
        result.update(historical_runtime_projection='identity-runtime213-v1', historical_runtime_contract=historical_contract(),
                      historical_limitations='Frozen identity vocabulary; runtime213 aliases project to legacy meanings. '
                         'Every legal candidate retained; unrepresentable large domains fail explicitly.')
    if visibility:
        from .hartford_native_features import DECKLIST_VERSION, NativeEncoder
        mode = args.visibility_mode
        if (mode not in visibility['arms'] or args.seed not in visibility['seeds']
                or args.parent_sha256 != visibility['parent_sha256'] or historical != visibility['historical_opponents']):
            raise ValueError('Decklist run differs from its matched study plan')
        result.update(protocol=DECKLIST_PROTOCOL, visibility_mode=mode, architecture=DECKLIST_VERSION,
            feature_fingerprint=NativeEncoder(manifest['cards'], visibility_mode=mode).manifest()['fingerprint'],
            opponent_recipe='diverse', historical_runtime_projection='identity-runtime227-v1',
            holdout_rounds=args.rounds, reserved_endpoint_games=0, diagnostic_gate_round=min(args.rounds,10),
            historical_opponents=historical, planned_runtime=visibility['runtime'],
            source_revision=visibility['source_revision'], study_sha256=digest_object(visibility),
            decklist_hashes=visibility['decklist_hashes'], training_decks=visibility['training_decks'],
            checkpoint_selection=visibility['selection'], evaluation_rounds=visibility['candidates'])
        from .decklist_experiment import training_rows
        result['schedule_sha256_by_round'] = {
            str(n): digest_object(training_rows(result, n)) for n in range(1, result['rounds'] + 1)}
    return result


def verify_runtime(config, pins):
    staged = config['protocol'] in STAGED_PROTOCOLS
    runtime = runtime_227 if staged else runtime_213
    if pins['revision'] != runtime.RUNTIME_REVISION or pins['observation_schema'] != runtime.RUNTIME_SCHEMA:
        raise ValueError(f"Experiment requires the pinned RustMage schema {runtime.RUNTIME_SCHEMA} revision")
    if config['protocol'] == DECKLIST_PROTOCOL:
        if pins != config['planned_runtime']:
            raise ValueError('Decklist runtime changed after study registration')
        return
    expected_hashes = STAGED_RUNTIME_HASHES
    if config['protocol'] in GAME_OUTCOME_PROTOCOLS:
        if (pins.get('playback_pipeline') == 'direct'
                or pins.get('library_sha256') == DIRECT_OUTCOME_RUNTIME_HASHES['library_sha256']):
            expected_hashes = DIRECT_OUTCOME_RUNTIME_HASHES
        else:
            expected_hashes = OUTCOME_RUNTIME_HASHES
    if staged and any(pins.get(key) != expected for key, expected in expected_hashes.items()):
        raise ValueError('Staged RustMage or Hartford encoder artifact differs from the validated release')


def staged_smoke_rows(rows, number):
    """Ten cyclically paired decks, four seat/start roles each and eight whole-game holdouts."""
    decks = tuple(HARTFORD_DECKS)
    selected = []
    for i, deck in enumerate(decks):
        opponent = decks[(i + number) % len(decks)]
        cell = sorted((r for r in rows if r['learner_deck'] == deck and r['opponent_deck'] == opponent),
                      key=lambda r: r['index'])
        held = None
        within_start_group = i % 5
        if within_start_group < 4:
            held = next(r for r in cell if r['partition'] == 'validation'
                        and r['learner_seat'] == within_start_group % 2)
        for seat in (0, 1):
            for start in ('P0', 'P1'):
                if held and (held['learner_seat'], held['starting_player']) == (seat, start):
                    selected.append(held)
                else:
                    selected.append(next(r for r in cell if r['partition'] == 'training'
                                         and r['learner_seat'] == seat and r['starting_player'] == start))
    return sorted(selected, key=lambda r: r['index'])


def planned(config, number, *, warmup=False):
    outcome_only = config['protocol'] in GAME_OUTCOME_PROTOCOLS
    if outcome_only and warmup:
        raise ValueError('Outcome-only critic warmup reuses the first training round')
    if not 1 <= number <= (max(1, config['warmup_games'] // 1000) if warmup else config['rounds']):
        raise ValueError('Round lies outside the frozen protocol')
    seed = config['warmup_seed'] if warmup else config['seed']
    if config['protocol'] == DECKLIST_PROTOCOL:
        from .decklist_experiment import training_rows
        rows = training_rows(config, number)
        if digest_object(rows) != config['schedule_sha256_by_round'][str(number)]:
            raise ValueError('Scheduled opponents or game identities differ from the decklist run manifest')
        return rows
    if config['protocol'] in STAGED_PROTOCOLS:
        rows = hartford_schedule.training_schedule(HARTFORD_DECKS, round_id=number, seed=seed)
        if config['smoke']:
            rows = staged_smoke_rows(rows, number)
        if outcome_only and number > config['holdout_rounds']:
            rows = [row for row in rows if row['partition'] == 'training']
        for row in rows:
            version = 0 if warmup else number - 1
            row.update(behavior_version=version, opponent_version=version)
            if outcome_only:
                # Reuse natural-terminal admission and score-only holdouts.
                row['outcome_only'] = True
                if 'intermediate_rewards' in config and row['partition'] == 'training':
                    row['intermediate_rewards'] = config['intermediate_rewards']
            else:
                row['backup_seats'] = [0, 1] if row['partition'] == 'training' and not warmup else []
        return rows
    result = training_schedule(tuple(HARTFORD_DECKS), round_id=number, seed=seed, recipe='diverse')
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
        staged = (dict(partition=row['partition'], behavior_version=row['behavior_version'],
                       learner_checkpoint_sha256=row['learner_checkpoint_sha256'])
                  if 'backup_seats' in row or row.get('outcome_only') else {})
        trajectories = [dict(t, game_id=row['seed'], policy_temperature=temperature,
                             adjudicated=False, **staged) for t in row['trajectories']]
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


def _seed_ranges(seeds):
    ranges = []
    for value in sorted(set(seeds)):
        if ranges and value == ranges[-1][1] + 1:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ranges


def continuation_configuration(config, source_run):
    """Admit a completed endpoint without resetting Adam, PCG or historical receipts."""
    if source_run is None:
        return config
    if config['protocol'] != STAGED_PROTOCOL or config['smoke'] or config['warmup_games'] != 0:
        raise ValueError('Continuation requires formal staged self-play without new warmup games')
    source_run = Path(source_run).resolve(strict=True)
    paths = {name: source_run / name for name in ('report.json', 'completion.json', 'manifest.json')}
    documents = {name: read(path) for name, path in paths.items()}
    report, completion, manifest = (documents[name] for name in paths)
    source = report['config']
    number = source['rounds']
    checkpoint = source_run / 'checkpoints' / f'round-{number:04d}'
    expected = completion.get('endpoint')
    if (report.get('status') != 'complete' or not completion.get('success')
            or not completion.get('reload_exact') or report.get('completion') != completion
            or manifest.get('config') != source or source.get('protocol') != STAGED_PROTOCOL
            or source.get('smoke') or completion.get('completed_rounds') != number
            or completion.get('completed_games') != number * source['games_per_round']
            or report.get('completed_games') != completion['completed_games']
            or [r['round'] for r in report['rounds']] != list(range(1, number + 1))
            or expected != report['checkpoints'].get(str(number))):
        raise ValueError('Continuation source is not a verified complete staged run')
    assert_complete_checkpoint(checkpoint, expected)
    state = read(checkpoint / 'state.json')
    if (state.get('round') != number or state.get('config') != source
            or state.get('round_result') != report['rounds'][-1]
            or 'trainer_rng_state' not in state or state.get('optimizer_steps', 0) <= 0
            or state.get('critic_optimizer_steps', 0) <= 0
            or Path(config['parent']).resolve() != (checkpoint / 'policy.keras').resolve()
            or config['parent_sha256'] != expected['policy.keras']
            or config['parent_manifest_sha256'] != expected['policy.manifest.json']
            or config['feature_fingerprint'] != source['feature_fingerprint']):
        raise ValueError('Continuation endpoint, optimizer state or feature contract differs')
    allowed = {'parent', 'parent_sha256', 'seed', 'rounds', 'checkpoint_selection',
               'diagnostic_gate_round', 'warmup_games', 'warmup_seed', 'warmup_actor',
               'warmup_critic_selection', 'actor_optimizer_initialization',
               'critic_optimizer_initialization', 'runtime_revision', 'penalty_acceptance',
               'penalty_acceptance_sha256', 'coverage_acceptance', 'coverage_acceptance_sha256',
               'inference_processes', 'opponent_inference_processes', 'record_inference_stats',
               'continuation'}
    differences = [k for k, value in source.items() if k not in allowed and config.get(k) != value]
    if differences:
        raise ValueError('Continuation training recipe differs: ' + ', '.join(sorted(differences)))
    seeds = []
    for result in report['rounds']:
        for path_key, hash_key in (('games_file', 'games_sha256'), ('schedule_file', 'schedule_sha256')):
            if sha256(result[path_key]) != result[hash_key]:
                raise ValueError('Continuation source outcome or schedule receipt changed')
        scheduled = read(result['schedule_file'])
        if len(scheduled) != source['games_per_round']:
            raise ValueError('Continuation source schedule is incomplete')
        seeds.extend(row['seed'] for row in scheduled)
    if 'warmup' in report:
        warmup = report['warmup']
        if sha256(warmup['games_file']) != warmup['games_sha256']:
            raise ValueError('Continuation historical warmup receipt changed')
        seeds.extend(row['seed'] for row in read(warmup['games_file']))
    prior_ranges = list(report.get('continuation', {}).get('prior_seed_ranges', [])) + _seed_ranges(seeds)
    first, last = hartford_schedule.training_seed_bounds(rounds=config['rounds'], seed=config['seed'])
    if any(first <= end and start <= last for start, end in prior_ranges):
        raise ValueError('Continuation game seeds overlap prior training or holdout games')
    lineage = dict(format='native-ppo-continuation-v1', source_run=str(source_run),
                   source_checkpoint=str(checkpoint), source_round=number,
                   prior_completed_games=report.get('continuation', {}).get('prior_completed_games', 0)
                                         + report['completed_games'],
                   checkpoint_hashes=expected, source_files={str(path): sha256(path) for path in paths.values()},
                   source_state=completion['state'], source_actor_sha256=completion['actor_sha256'],
                   actor_optimizer_steps=state['optimizer_steps'],
                   critic_optimizer_steps=state['critic_optimizer_steps'],
                   source_runtime_revision=source['runtime_revision'],
                   runtime_revision=config['runtime_revision'], prior_seed_ranges=prior_ranges,
                   new_seed_range=[first, last], new_games=config['rounds'] * config['games_per_round'],
                   new_warmup_games=0, optimizer_state_preserved=True, rng_state_preserved=True)
    return dict(config, continuation=lineage)


def verify_continuation(config):
    lineage = config.get('continuation')
    if lineage is None:
        return
    for path, expected in lineage['source_files'].items():
        if sha256(path) != expected:
            raise ValueError('Continuation source receipt changed')
    assert_complete_checkpoint(lineage['source_checkpoint'], lineage['checkpoint_hashes'])


def initialize_continuation(root, config):
    """Publish an exact endpoint copy as round zero, with honest continuation metadata."""
    verify_continuation(config)
    lineage = config['continuation']
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'round-0000'
    temporary = root / 'round-0000.continuation-tmp'
    if target.exists() or temporary.exists():
        raise FileExistsError('Continuation initialization requires an unused checkpoint directory')
    temporary.mkdir()
    source = Path(lineage['source_checkpoint'])
    for name in CHECKPOINT_FILES:
        if name != 'state.json':
            shutil.copy2(source / name, temporary / name)
    state = read(source / 'state.json')
    state = {k: v for k, v in state.items() if k not in ('warmup', 'round_result', 'continuation')}
    state.update(round=0, config=config, continuation=lineage)
    atomic_json(temporary / 'state.json', state)
    for name in CHECKPOINT_FILES:
        if name != 'state.json' and sha256(temporary / name) != lineage['checkpoint_hashes'][name]:
            raise ValueError('Continuation checkpoint copy changed a model or optimizer artifact')
    # Match the existing checkpoint publisher's durability guarantees.
    for path in temporary.iterdir():
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    def sync_directory(path):
        descriptor = os.open(path, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    sync_directory(temporary)
    temporary.rename(target)
    sync_directory(root)
    atomic_json(root / 'latest.json', dict(checkpoint=target.name))
    return target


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
            if 'backup_inputs' in result:
                backup = result['backup_inputs']
                if sha256(backup['path']) != backup['sha256']:
                    raise ValueError('Committed round backup-input manifest changed')
            if number in by_round and by_round[number] != result:
                raise ValueError('Round result differs from atomic checkpoint')
            by_round[number] = result
            if config['protocol'] in GAME_OUTCOME_PROTOCOLS and number == 1:
                report['warmup'] = result['critic_warmup']
        else:
            if config['protocol'] in GAME_OUTCOME_PROTOCOLS:
                continue
            if 'continuation' in config:
                if state.get('continuation') != config['continuation'] or 'warmup' in state:
                    raise ValueError('Continuation checkpoint lineage differs')
                verify_continuation(config)
                report['continuation'] = state['continuation']
                continue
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
    report['completed_games'] = sum(row['cohorts']['attempted_games'] for row in report['rounds'])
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
    initial_actor_steps = report.get('continuation', {}).get('actor_optimizer_steps', 0)
    if actor_steps <= initial_actor_steps:
        raise RuntimeError('Ten-round pilot admitted no actor optimizer updates')
    initialization = ({'continuation': report['continuation']} if 'continuation' in report
                      else {'warmup': report['warmup']['selection']})
    return dict(success=True, round=gate, accepted_actor_optimizer_steps=actor_steps,
        new_actor_optimizer_steps=actor_steps-initial_actor_steps,
        criterion='finite_state_and_nonzero_accepted_actor_updates',
        benchmark_used_for_selection=False,
        **initialization,
        last_validation=rounds[-1]['validation'],
        training_outcomes=[row['cohorts'] for row in rounds])
