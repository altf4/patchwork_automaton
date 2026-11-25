"""Pinned identity-to-attention continuation with exact inherited Adam and RNG state.

The attention branch changes representation only. Actor advantages and critic
labels remain Monte Carlo, and frozen identity opponents retain their function.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

PROFILE = 'attention-ab-v1'
PARENT_POLICY_SHA256 = '1517a7006c61ca0c17aaa711e7fa69e68e1f6e7f500b91a3bffb94ca2a689ca6'
ATTENTION = dict(attention_width=32, attention_heads=2, attention_seed=562611040)


def configure(config, args):
    from examples.train_hartford_ppo import checkpoint_hashes, checkpoint_bundle_sha256, sha256
    from .hartford_schedule import training_seed_bounds
    parent = args.fork_from.resolve()
    arm = {'compact-identity': 'control', 'compact-attention': 'attention'}.get(args.architecture)
    if (args.continuation_profile != PROFILE or arm is None or args.initialize_from is not None
            or args.initialize_from_sha256 or args.rounds != 50 or not args.skip_evaluations
            or args.opponent_recipe not in (None, 'diverse')
            or args.advantage_estimator not in (None, 'monte-carlo')):
        raise ValueError('Attention comparison requires identity/attention, MC, diverse opponents, 50 rounds and no evaluations')
    if (not args.fork_from_sha256 or checkpoint_bundle_sha256(parent) != args.fork_from_sha256
            or sha256(parent / 'policy.keras') != PARENT_POLICY_SHA256):
        raise ValueError('Attention parent checkpoint bundle or selected policy hash mismatch')
    state = json.loads((parent / 'state.json').read_text()); previous = state['config']
    report_path = parent.parent.parent / 'report.json'; report = json.loads(report_path.read_text())
    if (report.get('status') != 'complete' or report.get('completed_games') != 50000
            or report.get('lineage_checkpoint') != 150 or report.get('total_exposure_games') != 350000
            or report.get('checkpoints', {}).get('50') != checkpoint_hashes(parent)
            or report.get('evaluation_games') != 0 or report.get('evaluations')
            or len(report.get('rounds', [])) != 50 or parent.name != 'round-0050' or state.get('round') != 50
            or previous.get('architecture') != 'compact-identity-standard-v2'
            or previous.get('opponent_recipe') != 'diverse' or not previous.get('use_identity')
            or previous.get('use_rules') or not previous.get('skip_evaluations')
            or previous.get('advantage_estimator', 'monte-carlo') != 'monte-carlo'
            or 'trainer_rng_state' not in state or not state.get('optimizer_steps')
            or not state.get('critic_optimizer_steps')):
        raise ValueError('Attention requires the completed diverse checkpoint 50 at lineage 150')
    unchanged = ('learning_rate', 'value_learning_rate', 'train_batch', 'ppo_epochs', 'entropy_weight',
        'target_kl', 'max_state_kl', 'advantage_scale_floor', 'ppo_clip', 'value_max_steps',
        'critic_update_scope', 'critic_unroll', 'concurrent_updates', 'validation_fraction',
        'game_timeout', 'max_turns', 'max_decisions', 'compact_input_mib', 'training_decks',
        'workers', 'runners', 'inference_processes', 'opponent_inference_processes', 'playback', 'update_timeout')
    if any(config[k] != previous[k] for k in unchanged):
        raise ValueError('Attention continuation changed another inherited training setting')
    low, high = training_seed_bounds(rounds=args.rounds, seed=args.seed)
    prior_low, prior_high = training_seed_bounds(rounds=previous['rounds'], seed=previous['seed'])
    if not (high < prior_low or low > prior_high):
        raise ValueError('Attention continuation reuses parent collection seeds')
    opponents = previous['fork']['external_opponents']
    if set(opponents) != {'1025', '1050', '1075'}:
        raise ValueError('Attention requires the unchanged identity 25/50/75 opponent bank')
    for version, opponent in opponents.items():
        path = Path(opponent['path']); old = json.loads((path / 'state.json').read_text())
        if (checkpoint_hashes(path) != opponent['hashes'] or old.get('round') != int(version) - 1000
                or old['config'].get('architecture') != 'compact-identity-standard-v2'):
            raise ValueError('Pinned historical identity opponent changed')
    config.update(experiment='hartford-identity-attention-ab-v1', continuation_profile=PROFILE,
        architecture='compact-identity-standard-v2' if arm == 'control' else 'compact-attention-standard-v1',
        input_representation='sparse-identity-standard-v2', attention_arm=arm, **ATTENTION,
        initialization='continue_full_identity_checkpoint' if arm == 'control' else 'expand_identity_preserve_adam_rng',
        identity_width=16, use_identity=True, use_rules=False, weight_seed=previous['weight_seed'],
        opponent_recipe='diverse', opponent_mode='fork_diverse', advantage_estimator='monte-carlo',
        gae_lambda=.95, advantage_gamma=1., critic_target='terminal_outcome',
        fork=dict(parent_checkpoint=str(parent), parent_hashes=checkpoint_hashes(parent),
            parent_bundle_sha256=args.fork_from_sha256, parent_round=50, parent_lineage_checkpoint=150,
            parent_report=str(report_path), parent_report_sha256=sha256(report_path),
            parent_new_collection_games=50000, parent_total_exposure_games=350000, external_opponents=opponents))
    if args.resume:
        if args.output is None:
            raise ValueError('Attention resume requires --output')
        saved = json.loads((args.output / 'manifest.json').read_text())['config']
        # This profile has no mutable runtime/configuration amendment. Any later
        # authorized recovery must explicitly define its provenance transition.
        expected = dict(config, skip_evaluations=True)
        if saved != expected:
            raise ValueError('Attention resume changed the saved architecture or training protocol')
    return config


def compatible_opponent(model, config, *, evidence=None):
    """Convert pinned identity opponents without changing their policy function."""
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    from patchwork_automaton.neural.compact_attention_model import (CompactAttentionActorCritic,
        transfer_identity, assert_identity_transfer)
    if type(model) is CompactAttentionActorCritic:
        if any(getattr(model, key) != config[key] for key in ATTENTION):
            raise ValueError('Attention opponent configuration changed')
        return model
    if type(model) is not CompactIdentityActorCritic:
        raise ValueError('Attention opponent bank contains an unsupported architecture')
    target = transfer_identity(model, **{k: config[k] for k in ATTENTION})
    proof = assert_identity_transfer(model, target)
    if evidence is not None:
        evidence.update(proof)
    return target


def _array_hash(value):
    import numpy as np
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode()); digest.update(repr(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def _restore(model, checkpoint, state):
    """Restore only the exact pinned directory, regardless of a latest pointer."""
    import numpy as np
    from patchwork_automaton.neural.experiment import make_trainer
    trainer = make_trainer(model, state['config'])
    for name, optimizer, step_key in [('optimizer.npz', trainer.optimizer, 'optimizer_steps'),
            ('critic-optimizer.npz', trainer.critic_optimizer, 'critic_optimizer_steps')]:
        with np.load(Path(checkpoint) / name, allow_pickle=False) as archive:
            if set(archive.files) != {f'v{i}' for i in range(len(optimizer.variables))}:
                raise ValueError('Pinned optimizer variable mismatch')
            for i, variable in enumerate(optimizer.variables):
                value = archive[f'v{i}']
                if value.shape != tuple(variable.shape) or not np.isfinite(value).all():
                    raise ValueError('Pinned optimizer shape or finite-state mismatch')
                variable.assign(value)
        if int(optimizer.iterations) != state[step_key]:
            raise ValueError('Pinned optimizer iteration mismatch')
    trainer.rng.bit_generator.state = deepcopy(state['trainer_rng_state'])
    return trainer


def _optimizer_transfer(source, target, pairs, novel, *, assign):
    """Map Adam slots by explicit model-variable identity, never by shape alone."""
    import numpy as np
    if any(not np.isfinite(np.asarray(v)).all() for optimizer in (source, target) for v in optimizer.variables):
        raise ValueError('Nonfinite Adam transfer state')
    old_variables = list(source._trainable_variables); new_variables = list(target._trainable_variables)
    if (len(source.variables) != 2 + 2 * len(old_variables)
            or len(target.variables) != 2 + 2 * len(new_variables)
            or len(source._momentums) != len(old_variables) or len(source._velocities) != len(old_variables)
            or len(target._momentums) != len(new_variables) or len(target._velocities) != len(new_variables)):
        raise ValueError('Unsupported Adam slot layout')
    old_indices = {id(v): i for i, v in enumerate(old_variables)}
    new_indices = {id(v): i for i, v in enumerate(new_variables)}
    if ({id(old) for old, _ in pairs} != set(old_indices)
            or len(pairs) != len(old_variables)
            or {id(new) for _, new in pairs} & {id(v) for v in novel}
            or {id(new) for _, new in pairs} | {id(v) for v in novel} != set(new_indices)):
        raise ValueError('Adam transfer variable map is incomplete or overlapping')
    evidence = []
    for label, old, new in [('iteration', source.iterations, target.iterations),
                            ('learning_rate', source.learning_rate, target.learning_rate)]:
        if assign: new.assign(old)
        if not np.array_equal(np.asarray(old), np.asarray(new)):
            raise ValueError('Inherited Adam scalar changed')
        evidence.append(dict(kind=label, sha256=_array_hash(old)))
    for old, new in pairs:
        oi = old_indices[id(old)]; ni = new_indices[id(new)]
        for label, old_slots, new_slots in [('momentum', source._momentums, target._momentums),
                                          ('velocity', source._velocities, target._velocities)]:
            value = np.asarray(old_slots[oi]); destination = new_slots[ni]
            if value.shape != tuple(destination.shape):
                raise ValueError('Inherited Adam slot shape changed')
            if assign: destination.assign(value)
            if not np.array_equal(value, np.asarray(destination)):
                raise ValueError('Inherited Adam slot changed')
            evidence.append(dict(kind=label, source_index=oi, target_index=ni,
                shape=list(value.shape), sha256=_array_hash(value)))
    for variable in novel:
        i = new_indices[id(variable)]
        for slots in (target._momentums, target._velocities):
            if assign: slots[i].assign(np.zeros(tuple(slots[i].shape), np.asarray(slots[i]).dtype))
            if np.any(np.asarray(slots[i])):
                raise ValueError('New attention parameter Adam moments are not zero')
    return dict(inherited=evidence, new_parameter_indices=sorted(new_indices[id(v)] for v in novel),
                new_moments_zero=True, inherited_steps=int(source.iterations))


def transfer_training_state(source, source_trainer, config):
    """Add the branch, retaining every old parameter/Adam slot, step and PCG state."""
    from patchwork_automaton.neural.compact_attention_model import transfer_identity
    from patchwork_automaton.neural.experiment import make_trainer
    target = transfer_identity(source, **{k: config[k] for k in ATTENTION})
    trainer = make_trainer(target, config)
    _transfer_evidence(source, source_trainer, target, trainer, config, assign=True)
    return target, trainer


def _transfer_evidence(source, source_trainer, target, trainer, config, *, assign=False):
    from patchwork_automaton.neural.compact_attention_model import (
        inherited_variable_pairs, novel_variables, assert_identity_transfer)
    if any(getattr(target, key) != config[key] for key in ATTENTION):
        raise ValueError('Initial attention model configuration changed')
    model_evidence = assert_identity_transfer(source, target)
    optimizers = {}
    for branch, name in [('actor', 'optimizer'), ('critic', 'critic_optimizer')]:
        optimizers[branch] = _optimizer_transfer(getattr(source_trainer, name), getattr(trainer, name),
            list(inherited_variable_pairs(source, target, branch=branch)),
            list(novel_variables(target, branch=branch)), assign=assign)
    if assign:
        trainer.rng.bit_generator.state = deepcopy(source_trainer.rng.bit_generator.state)
    if trainer.rng.bit_generator.state != source_trainer.rng.bit_generator.state:
        raise ValueError('Inherited trainer RNG changed')
    return dict(schema=1, parent_hashes=config['fork']['parent_hashes'],
        attention={k: config[k] for k in ATTENTION}, model=model_evidence, optimizers=optimizers,
        trainer_rng_state=deepcopy(trainer.rng.bit_generator.state),
        optimizer_policy='Inherited Adam moments and iterations exact; new parameter moments zero')


def audit_transfer(checkpoint, config):
    """Read-only CP0 transfer audit, including the original pinned parent state."""
    from examples.train_hartford_ppo import checkpoint_hashes, sha256
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    checkpoint = Path(checkpoint); parent = Path(config['fork']['parent_checkpoint'])
    if (checkpoint_hashes(parent) != config['fork']['parent_hashes']
            or sha256(config['fork']['parent_report']) != config['fork']['parent_report_sha256']):
        raise ValueError('Attention transfer parent changed')
    state = json.loads((checkpoint / 'state.json').read_text())
    old_state = json.loads((parent / 'state.json').read_text())
    if state['config'] != config or state['round'] != 0 or state.get('lineage_checkpoint') != 150:
        raise ValueError('Attention initial checkpoint metadata changed')
    for key in ('optimizer_steps', 'critic_optimizer_steps', 'trainer_rng_state'):
        if state.get(key) != old_state.get(key):
            raise ValueError('Inherited optimizer steps or RNG metadata changed')
    if state.get('parent_state_sha256') != config['fork']['parent_hashes']['state.json']:
        raise ValueError('Initial parent-state pin changed')
    if config.get('attention_arm') == 'control':
        for name, digest in config['fork']['parent_hashes'].items():
            if name != 'state.json' and sha256(checkpoint / name) != digest:
                raise ValueError('Control initial model or optimizer bytes changed')
        record_path = checkpoint.parent.parent / 'fork-provenance.json'
        provenance = json.loads(record_path.read_text())
        if provenance['fork'] != config['fork'] or provenance['original_parent_state'] != old_state:
            raise ValueError('Control initial fork provenance changed')
        return dict(record=str(record_path), record_sha256=sha256(record_path), evidence=dict(
            model_and_optimizer_files_byte_identical=True, optimizer_steps=state['optimizer_steps'],
            critic_optimizer_steps=state['critic_optimizer_steps'], trainer_rng_state=state['trainer_rng_state']))
    if config.get('attention_arm') != 'attention':
        raise ValueError('Unknown attention experiment arm')
    record_path = checkpoint.parent.parent / 'attention-transfer.json'
    if sha256(record_path) != state.get('attention_transfer_sha256'):
        raise ValueError('Attention transfer evidence hash changed')
    source = StandardPolicy.load(parent / 'policy.keras').model
    target = StandardPolicy.load(checkpoint / 'policy.keras').model
    source_trainer = _restore(source, parent, old_state); trainer = _restore(target, checkpoint, state)
    evidence = _transfer_evidence(source, source_trainer, target, trainer, config)
    if evidence != json.loads(record_path.read_text()):
        raise ValueError('Attention transfer evidence changed')
    return dict(record=str(record_path), record_sha256=sha256(record_path), evidence=evidence)


def prepare_checkpoint(output, config):
    """Caller holds run.lock. Publish the expanded CP0 and its transfer evidence."""
    from examples.train_hartford_ppo import atomic_json, pin_json, sha256, checkpoint_hashes
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.experiment import save_checkpoint
    from patchwork_automaton.neural.devices import device_scope
    output = Path(output); fork = config['fork']; parent = Path(fork['parent_checkpoint'])
    if (checkpoint_hashes(parent) != fork['parent_hashes']
            or sha256(fork['parent_report']) != fork['parent_report_sha256']):
        raise ValueError('Attention parent checkpoint or completion report changed')
    original = json.loads((parent / 'state.json').read_text())
    root = output / 'checkpoints'; destination = root / 'round-0000'
    if not destination.exists():
        with device_scope('cpu'):
            source = StandardPolicy.load(parent / 'policy.keras').model
            source_trainer = _restore(source, parent, original)
            target, trainer = transfer_training_state(source, source_trainer, config)
            evidence = _transfer_evidence(source, source_trainer, target, trainer, config)
            pin_json(output / 'attention-transfer.json', evidence)
            state = {key: value for key, value in original.items() if key != 'round_result'}
            state.update(round=0, config=config, lineage_checkpoint=150,
                parent_state_sha256=fork['parent_hashes']['state.json'],
                attention_transfer_sha256=sha256(output / 'attention-transfer.json'))
            save_checkpoint(root, target, trainer, state, policy_type=StandardPolicy)
    with device_scope('cpu'):
        audit_transfer(destination, config)
    provenance = dict(schema=1, fork=fork, original_parent_state=original,
        preserved='Inherited model variables, Adam moments/steps and trainer RNG exact; new attention moments zero',
        attention_transfer_sha256=sha256(output / 'attention-transfer.json'),
        local_checkpoint_zero_lineage_checkpoint=150, new_rounds=config['rounds'])
    pin_json(output / 'fork-provenance.json', provenance)
    report_path = output / 'report.json'
    if not report_path.exists():
        atomic_json(report_path, dict(status='prepared', config=config, rounds=[],
            checkpoints={'0': checkpoint_hashes(destination)}, evaluations={}, completed_games=0,
            lineage_checkpoint=150, parent_total_exposure_games=350000,
            started_at=datetime.now(timezone.utc).isoformat()))
    return json.loads(report_path.read_text())
