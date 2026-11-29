import json
from pathlib import Path

import pytest

from examples.train_tactical_stage import parse_args
from patchwork_automaton.replay import control_pretraining as control, etb_pretraining as etb, tactical_stage
from patchwork_automaton.replay.cache_hartford_native import digest


@pytest.fixture
def pack(tmp_path, monkeypatch):
    root = tmp_path / 'etb-removal-v1'
    where = root / 'data/full'
    where.mkdir(parents=True)
    coverage = where / 'coverage.json'
    coverage.write_text('{}')
    source = where / 'manifest.json'
    source.write_text(json.dumps(dict(runtime={}, coverage_sha256=digest(coverage))))
    path = root / 'packed/dataset.json'
    path.parent.mkdir()
    path.write_text(json.dumps(dict(families=['etb_removal'], source_manifest_sha256=digest(source), runtime={},
        scored_partitions=[], checkpoint_sha256=control.PROMOTED_POLICY, encoder_fingerprint=control.ENCODER_FINGERPRINT,
        representation=control.VERSION)))
    monkeypatch.setattr(etb, 'RELEASE', dict(family='etb_removal', dataset_sha256=digest(path),
        source_manifest_sha256=digest(source), updates=8, training_parents=64))
    return path


def test_cached_etb_labels_require_registered_source_and_unscored_pack(pack):
    data = json.loads(pack.read_bytes())
    replay = dict(representation=control.VERSION, encoder=dict(fingerprint=control.ENCODER_FINGERPRINT))
    etb.admit_pack(pack, data, replay)
    for changed in ({'scored_partitions': ['training']}, {'families': ['removal']}, {'encoder_fingerprint': 'changed'}):
        with pytest.raises(ValueError, match='registered unscored pack'):
            etb.admit_pack(pack, dict(data, **changed), replay)
    (pack.parent.parent / 'data/full/coverage.json').write_bytes(b'edited')
    with pytest.raises(ValueError, match='source manifest or its coverage'):
        etb.admit_pack(pack, data, replay)


@pytest.mark.parametrize('already_base', [False, True])
def test_order_and_receipts_for_new_and_pretrained_parents(tmp_path, monkeypatch, pack, already_base):
    parent = tmp_path / 'actor.keras'
    parent.write_bytes(b'G' if already_base else b'imitation')
    manifest = parent.with_suffix('.manifest.json')
    manifest.write_text(json.dumps(dict(representation=control.VERSION, fingerprint=control.ENCODER_FINGERPRINT)))
    if already_base:
        monkeypatch.setattr(control, 'PROMOTED_POLICY', digest(parent))
        monkeypatch.setattr(control, 'PROMOTED_MANIFEST', digest(manifest))
        data = json.loads(pack.read_bytes())
        pack.write_text(json.dumps(dict(data, checkpoint_sha256=digest(parent))))
        monkeypatch.setitem(etb.RELEASE, 'dataset_sha256', digest(pack))
    replay = tmp_path / 'replay.json'
    replay.write_text('{}')
    monkeypatch.setattr(control, 'REPLAY_SHA256', digest(replay))
    stages = []

    def train(args):
        stages.append(args.protocol)
        if args.protocol == 'etb-removal':
            assert args.tactical == pack and args.tactical_batch_size == 32 and args.max_tactical_passes == 1
            assert args.parent == (parent if already_base else tmp_path / 'run/base/selected/policy.keras')
            assert args.parent_sha256 == digest(args.parent)
        policy = args.output / 'model.keras'
        policy.write_bytes(args.protocol.encode())
        policy.with_suffix('.manifest.json').write_bytes(manifest.read_bytes())
        receipt = control.completion_receipt(digest(policy), digest(manifest), digest(args.parent))
        result = dict(status='selected', winner=dict(model_sha256=digest(policy), manifest_sha256=digest(manifest),
            update=etb.RELEASE['updates'] if args.protocol=='etb-removal' else control.UPDATES))
        result['checkpoint'] = tactical_stage.publish_selected(args.output, policy, digest(policy), digest(manifest),
            pretraining=receipt if args.protocol == 'control' else None)
        (args.output / 'selection.json').write_text(json.dumps(result))
        return result
    monkeypatch.setattr(tactical_stage, '_run', train)
    args = parse_args(['--output', str(tmp_path / 'run'), '--parent', str(parent), '--replay', str(replay),
                       '--supplement', str(pack)])
    preview = etb.plan(args)
    assert preview['base_updates'] == (0 if already_base else control.UPDATES)
    assert preview['supplement_updates'] == etb.RELEASE['updates'] and not args.output.exists()
    selection = tactical_stage.run(args)
    assert stages == (['etb-removal'] if already_base else ['control', 'etb-removal'])
    assert selection['winner']['update'] == etb.RELEASE['updates'] and selection['pretraining_status']=='trained'
    model = args.output / selection['checkpoint']
    receipt = json.loads(model.with_suffix('.pretraining.json').read_bytes())
    assert receipt['supplement'] == selection['supplement']
    assert receipt['parent_sha256'] == (control.ENCODER_PARENT_SHA256 if already_base else digest(parent))

    # A certified output skips both exercises, even with the archive offline.
    stages.clear()
    second = parse_args(['--output',str(tmp_path / 'second'),'--parent',str(model),'--replay','missing'])
    assert etb.plan(second)['supplement_updates'] == etb.plan(second)['base_updates'] == 0
    skipped = tactical_stage.run(second)
    assert not stages and skipped['pretraining_status']=='already_pretrained' and skipped['winner']['update']==0
    assert json.loads((second.output/'selected/policy.pretraining.json').read_bytes()) == receipt
    # A raw PPO checkpoint carries the stage through its frozen initializer and
    # the checksums in the native training run's committed inventory.
    if already_base:
        rl = tmp_path / 'rl'
        final = rl / 'checkpoints/round-0001/policy.keras'
        final.parent.mkdir(parents=True)
        final.write_bytes(b'ppo-after-supplement')
        final.with_suffix('.manifest.json').write_bytes(manifest.read_bytes())
        state = final.with_name('state.json')
        state.write_text(json.dumps(dict(round=1, config=dict(
            parent=str(model), parent_sha256=digest(model), parent_manifest_sha256=digest(manifest)))))
        (rl/'report.json').write_text(json.dumps({'checkpoints': {'1': {
            p.name:digest(p) for p in (state, final, final.with_suffix('.manifest.json'))}}}))
        planned = etb.plan(parse_args(['--parent',str(final),'--output',str(tmp_path/'next')]))
        assert planned['base_updates'] == planned['supplement_updates'] == 0
    with pytest.raises(ValueError, match='different supervised-stage protocol'):
        tactical_stage.run(parse_args(['--output',str(args.output),'--parent',str(model)]))
    receipt['supplement']['dataset_sha256']='old'
    model.with_suffix('.pretraining.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='receipt differs'):
        tactical_stage.run(second)


def test_early_protocol_resume_stays_on_original_control(tmp_path):
    (tmp_path / 'protocol.json').write_text(json.dumps({'format': 'control-pretraining-v1'}))
    assert parse_args(['--output', str(tmp_path), '--parent','actor.keras']).protocol == 'control'


def test_registered_model_card_only_inherits_completed_supplement(tmp_path, pack):
    model = tmp_path / 'policy.keras'
    model.write_bytes(b'ppo-checkpoint')
    manifest = model.with_suffix('.manifest.json')
    manifest.write_text(json.dumps(dict(representation=control.VERSION, fingerprint=control.ENCODER_FINGERPRINT)))
    model_sha, manifest_sha = digest(model), digest(manifest)
    base = control.completion_receipt(model_sha, manifest_sha, control.ENCODER_PARENT_SHA256)
    combined = dict(base, supplement=etb.supplement_receipt(control.PROMOTED_POLICY))
    card = dict(checkpoint=model.name, parent_sha256=control.PROMOTED_POLICY, pretraining=combined,
                files={model.name: model_sha, manifest.name: manifest_sha})
    where = tmp_path / 'base-model.json'
    where.write_text(json.dumps(card))
    assert control.prior_pretraining(model, model_sha, manifest_sha) == combined
    where.write_text(json.dumps(dict(card, pretraining=dict(combined, completed=False))))
    assert control.prior_pretraining(model, model_sha, manifest_sha) == base
