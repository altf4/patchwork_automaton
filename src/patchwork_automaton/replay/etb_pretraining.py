"""Apply the cached ETB-removal supplement after the frozen Control curriculum."""
import json
from pathlib import Path
from types import SimpleNamespace

from . import control_pretraining as control
from .cache_hartford_native import atomic_json, digest


RELEASE = json.loads((Path(__file__).resolve().parents[1] / 'data/etb-removal-pretraining.json').read_bytes())
RELATIVE_DATA = Path('replays/numpy/etb-removal-v1/packed/dataset.json')


def default_dataset():
    roots = (*Path.cwd().parents, *Path(__file__).resolve().parents, Path.home() / 'Code/mtgo-bot')
    for root in (Path.cwd(), *roots):
        if (root / RELATIVE_DATA).is_file():
            return root / RELATIVE_DATA
    raise FileNotFoundError(f'Missing saved ETB removal curriculum: {RELATIVE_DATA}')


def supplement_receipt(parent_sha):
    return {key: RELEASE[key] for key in ('dataset_sha256', 'source_manifest_sha256', 'updates')} | {
        'parent_sha256': parent_sha}


def verify_release(path, packed):
    from .tactical_cutoff import sealed_training_counts
    if (digest(path) != RELEASE['dataset_sha256']
            or packed.get('source_manifest_sha256') != RELEASE['source_manifest_sha256']
            or packed.get('families') != [RELEASE['family']]
            or packed.get('checkpoint_sha256') != control.PROMOTED_POLICY
            or packed.get('scored_partitions') != []
            or packed.get('encoder_fingerprint') != control.ENCODER_FINGERPRINT
            or packed.get('representation') != control.VERSION):
        raise ValueError('ETB removal training needs the registered unscored pack')
    source_path = path.parent.parent / 'data/full/manifest.json'
    source = json.loads(source_path.read_bytes())
    if (digest(source_path) != RELEASE['source_manifest_sha256'] or packed['runtime'] != source['runtime']
            or digest(source_path.with_name('coverage.json')) != source['coverage_sha256']):
        raise ValueError('ETB removal source manifest or its coverage changed')
    if source.get('production', {}).get('cutoff_sha256'):
        quotas, _ = sealed_training_counts(source, source_path.parent.parent / 'cutoff.json')
        if quotas != {RELEASE['family']: RELEASE['training_parents']}:
            raise ValueError('ETB removal source cutoff differs from the registered dose')


def admit_pack(path, packed, replay):
    verify_release(path, packed)
    if replay['encoder']['fingerprint'] != control.ENCODER_FINGERPRINT or replay.get('representation') != control.VERSION:
        raise ValueError('ETB removal curriculum and replay encoder differ')


def inputs(args):
    parent_sha = digest(args.parent)
    if args.parent_sha256 is not None and args.parent_sha256 != parent_sha:
        raise ValueError('Starting policy checksum differs')
    manifest_sha = digest(args.parent.with_suffix('.manifest.json'))
    prior = control.prior_pretraining(args.parent, parent_sha, manifest_sha)
    tactical = None
    if not prior or 'supplement' not in prior:
        tactical = args.supplement or default_dataset()
        verify_release(tactical, json.loads(tactical.read_bytes()))
        if digest(args.replay) != control.REPLAY_SHA256:
            raise ValueError('Ordinary replay differs from the registered Control replay dataset')
    return parent_sha, manifest_sha, prior, tactical


def plan(args):
    parent_sha, _, prior, tactical = inputs(args)
    return dict(parent_sha256=parent_sha, base_updates=0 if prior else control.UPDATES,
                supplement_updates=RELEASE['updates'] if tactical else 0,
                supplement_dataset_sha256=RELEASE['dataset_sha256'])


def run_standard(args):
    from .tactical_stage import freeze_protocol, publish_selected, run

    root = args.output
    parent_sha, manifest_sha, prior, tactical = inputs(args)
    protocol = dict(format='control-pretraining-v2', parent_sha256=parent_sha,
                    parent_manifest_sha256=manifest_sha, base_dataset_sha256=control.DATASET_SHA256,
                    supplement=RELEASE)
    freeze_protocol(root, protocol)
    if tactical is None:
        model = args.parent
        receipt = prior
        winner = dict(model_sha256=parent_sha, manifest_sha256=manifest_sha, update=0)
        status = 'already_pretrained'
    else:
        if prior:
            base_checkpoint, base_receipt = args.parent, prior
        else:
            base_root = root / 'base'
            base = run(SimpleNamespace(**(vars(args) | dict(protocol='control', output=base_root))))
            base_checkpoint = base_root / base['checkpoint']
            base_receipt = json.loads(base_checkpoint.with_suffix('.pretraining.json').read_bytes())
        base_sha = digest(base_checkpoint)
        supplement_root = root / 'etb-removal'
        options = vars(args) | dict(protocol='etb-removal', output=supplement_root, parent=base_checkpoint,
            parent_sha256=base_sha, tactical=tactical, cutoff_source=None, min_tactical_presentations=1,
            parents_per_routine=RELEASE['training_parents'], max_tactical_passes=1, tactical_batch_size=32)
        supplement = run(SimpleNamespace(**options))
        model = supplement_root / supplement['checkpoint']
        winner = supplement['winner']
        receipt = dict(base_receipt, policy_sha256=winner['model_sha256'], manifest_sha256=winner['manifest_sha256'],
                       supplement=supplement_receipt(base_sha))
        status = 'trained'
    checkpoint = publish_selected(root, model, winner['model_sha256'], winner['manifest_sha256'], pretraining=receipt)
    selection = dict(status='selected', pretraining_status=status, parent_sha256=parent_sha,
                     winner=winner, checkpoint=checkpoint, supplement=receipt['supplement'])
    atomic_json(root / 'selection.json', selection)
    return selection
