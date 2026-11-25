"""Matched 5K-rollout continuations with inherited or fresh actor/critic Adam.

Only checkpoint-zero preparation may reset Adam. Normal checkpoint restoration
loads the saved optimizer arrays and iteration counters without modification.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

from . import hartford_rollout_ab as rollout
from .hartford_rollout_ab import GAMES_PER_ARM, PARENT_EXPOSURE, PARENT_LINEAGE, PARENT_POLICY_SHA256


PROFILE = 'adam-ab-v1'
ARM_STATES = ('inherited', 'fresh')
ROUNDS = 10
GAMES_PER_ROUND = 5000
OPTIMIZERS = (('actor', 'optimizer.npz', 'optimizer_steps', 'learning_rate'),
              ('critic', 'critic-optimizer.npz', 'critic_optimizer_steps', 'value_learning_rate'))


def configure(config, args):
    """Reuse the rollout A/B's exact parent and 5K PPO protocol admission."""
    if (args.continuation_profile != PROFILE or args.adam_state not in ARM_STATES
            or args.rounds != ROUNDS or args.games_per_round != GAMES_PER_ROUND):
        raise ValueError('Adam A/B requires an explicit inherited/fresh arm and ten 5K rounds')
    config = rollout.configure(config, args)
    if config['value_max_steps'] != 785:
        raise ValueError('Adam A/B requires the unchanged 5K-rollout critic step cap of 785')
    config.update(experiment='hartford-identity-adam-ab-v1', continuation_profile=PROFILE,
                  initialization='continue_identity_checkpoint_adam_ab', adam_state=args.adam_state)
    if args.resume:
        if args.output is None:
            raise ValueError('Adam resume requires --output')
        saved = json.loads((args.output / 'manifest.json').read_text())['config']
        if saved != dict(config, skip_evaluations=True):
            raise ValueError('Adam resume changed the saved optimizer arm or training protocol')
    return config


def _parent_state(config):
    from examples.train_hartford_ppo import checkpoint_hashes, sha256
    if config.get('continuation_profile') != PROFILE or config.get('adam_state') not in ARM_STATES:
        raise ValueError('Invalid Adam continuation profile or arm')
    fork = config['fork']
    parent = Path(fork['parent_checkpoint'])
    if checkpoint_hashes(parent) != fork['parent_hashes']:
        raise ValueError('Adam parent checkpoint changed')
    if sha256(fork['parent_report']) != fork['parent_report_sha256']:
        raise ValueError('Adam parent completion report changed')
    return json.loads((parent / 'state.json').read_text())


def _checkpoint_state(config, original):
    state = {key: value for key, value in original.items() if key != 'round_result'}
    state.update(round=0, config=config, lineage_checkpoint=config['fork']['parent_lineage_checkpoint'],
                 parent_state_sha256=config['fork']['parent_hashes']['state.json'])
    if config['adam_state'] == 'fresh':
        state.update(optimizer_steps=0, critic_optimizer_steps=0)
    return state


def _optimizer_arrays(path, state, step_key):
    """Validate the production Adam layout: iteration, rate, then m/v pairs."""
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        if (len(archive.files) < 4 or len(archive.files) % 2
                or set(archive.files) != {f'v{i}' for i in range(len(archive.files))}):
            raise ValueError('Unsupported Adam archive layout')
        arrays = {f'v{i}': archive[f'v{i}'].copy() for i in range(len(archive.files))}
    steps, rate = arrays['v0'], arrays['v1']
    if (steps.shape != () or steps.dtype.kind not in 'iu' or int(steps) != state[step_key]
            or int(steps) < 0 or rate.shape != () or rate.dtype.kind != 'f'
            or not np.isfinite(rate) or rate <= 0):
        raise ValueError('Adam iteration or learning-rate mismatch')
    for index in range(2, len(arrays), 2):
        first, second = arrays[f'v{index}'], arrays[f'v{index + 1}']
        if (first.shape != second.shape or first.dtype != second.dtype or first.dtype.kind != 'f'
                or not np.isfinite(first).all() or not np.isfinite(second).all()):
            raise ValueError('Invalid Adam momentum/velocity pair')
    return arrays


def _evidence(checkpoint, config, original):
    import numpy as np
    from examples.train_hartford_ppo import checkpoint_hashes, sha256
    checkpoint = Path(checkpoint)
    parent = Path(config['fork']['parent_checkpoint'])
    state = json.loads((checkpoint / 'state.json').read_text())
    if state != _checkpoint_state(config, original):
        raise ValueError('Adam checkpoint-zero state or RNG changed')
    for name in ('policy.keras', 'policy.manifest.json'):
        if sha256(checkpoint / name) != config['fork']['parent_hashes'][name]:
            raise ValueError('Adam checkpoint-zero policy or manifest changed')
    fresh = config['adam_state'] == 'fresh'
    optimizers = {}
    for role, name, step_key, _ in OPTIMIZERS:
        source = _optimizer_arrays(parent / name, original, step_key)
        target = _optimizer_arrays(checkpoint / name, state, step_key)
        if set(source) != set(target):
            raise ValueError('Adam checkpoint-zero variable count changed')
        for key, value in source.items():
            actual = target[key]
            expected = np.zeros_like(value) if fresh and key != 'v1' else value
            if (actual.shape != value.shape or actual.dtype != value.dtype
                    or not np.array_equal(actual, expected)):
                raise ValueError(f'Adam checkpoint-zero {role} {key} changed')
        if not fresh and sha256(checkpoint / name) != config['fork']['parent_hashes'][name]:
            raise ValueError('Inherited Adam archive is not byte-identical')
        optimizers[role] = dict(parent_steps=original[step_key], checkpoint_zero_steps=state[step_key],
            learning_rate_preserved=True, moments_zero=all(not np.any(v) for k, v in target.items() if int(k[1:]) >= 2),
            slot_count=len(target) - 2, source_sha256=sha256(parent / name), target_sha256=sha256(checkpoint / name))
    return dict(schema=1, adam_state=config['adam_state'],
        original_parent_hashes=config['fork']['parent_hashes'], checkpoint_zero_hashes=checkpoint_hashes(checkpoint),
        policy_and_manifest_byte_identical=True, trainer_rng_state_preserved=True,
        reset_applied_at_checkpoint_zero=fresh, optimizers=optimizers)


def _provenance(config, original):
    return dict(schema=1, fork=config['fork'], original_parent_state=original,
        adam_state=config['adam_state'], reset_scope='checkpoint-zero-only',
        preserved='Policy and policy manifest are byte-identical; trainer RNG and Adam learning rates are retained',
        local_checkpoint_zero_lineage_checkpoint=config['fork']['parent_lineage_checkpoint'], new_rounds=config['rounds'])


def audit_transfer(checkpoint, config):
    """Recompute and compare the immutable CP0 proof, including on resume."""
    checkpoint = Path(checkpoint)
    output = checkpoint.parent.parent
    original = _parent_state(config)
    evidence = _evidence(checkpoint, config, original)
    if json.loads((output / 'adam-state-transfer.json').read_text()) != evidence:
        raise ValueError('Adam checkpoint-zero transfer evidence changed')
    if json.loads((output / 'fork-provenance.json').read_text()) != _provenance(config, original):
        raise ValueError('Adam fork provenance changed')
    return evidence


def prepare_checkpoint(output, config):
    """Create CP0 once under the caller's run lock; later calls audit only."""
    import numpy as np
    from examples.train_hartford_ppo import CHECKPOINT_FILES, atomic_json, checkpoint_hashes, pin_json
    output = Path(output)
    root = output / 'checkpoints'
    destination = root / 'round-0000'
    original = _parent_state(config)
    if not destination.exists():
        if (output / 'report.json').exists() or (root / 'latest.json').exists() or list(root.glob('round-*')):
            raise ValueError('Refusing to reset Adam in an existing experiment with missing checkpoint zero')
        root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.round-0000-', dir=root))
        try:
            parent = Path(config['fork']['parent_checkpoint'])
            for name in CHECKPOINT_FILES:
                if name != 'state.json':
                    # Pinned parent artifacts may be read-only. The child
                    # archive must be writable for its one-time fresh reset.
                    shutil.copyfile(parent / name, temporary / name)
            if config['adam_state'] == 'fresh':
                for _, name, step_key, _ in OPTIMIZERS:
                    arrays = _optimizer_arrays(parent / name, original, step_key)
                    np.savez(temporary / name, **{key: value if key == 'v1' else np.zeros_like(value)
                                                for key, value in arrays.items()})
            atomic_json(temporary / 'state.json', _checkpoint_state(config, original))
            evidence = _evidence(temporary, config, original)
            pin_json(output / 'fork-provenance.json', _provenance(config, original))
            pin_json(output / 'adam-state-transfer.json', evidence)
            for path in temporary.iterdir():
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
            temporary.rename(destination)
            atomic_json(root / 'latest.json', {'checkpoint': destination.name})
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    audit_transfer(destination, config)
    report_path = output / 'report.json'
    if not report_path.exists():
        atomic_json(report_path, dict(status='prepared', config=config, rounds=[],
            checkpoints={'0': checkpoint_hashes(destination)}, evaluations={}, evaluation_games=0, completed_games=0,
            lineage_checkpoint=config['fork']['parent_lineage_checkpoint'],
            parent_total_exposure_games=config['fork']['parent_total_exposure_games'],
            total_exposure_games=config['fork']['parent_total_exposure_games'],
            started_at=datetime.now(timezone.utc).isoformat()))
    report = json.loads(report_path.read_text())
    if report['config'] != config or report['checkpoints']['0'] != checkpoint_hashes(destination):
        raise ValueError('Adam report configuration or checkpoint-zero pin changed')
    return report
