import json
from types import SimpleNamespace

import pytest

from examples.train_tactical_stage import parse_args
from patchwork_automaton.replay import control_pretraining as control
from patchwork_automaton.replay import precomputed_curriculum, tactical_stage, train_hartford_native
from patchwork_automaton.replay.cache_hartford_native import digest


@pytest.fixture
def parent(tmp_path):
    path = tmp_path/'model'/'policy.keras'
    path.parent.mkdir()
    path.write_bytes(b'parent')
    path.with_suffix('.manifest.json').write_text(json.dumps(
        dict(representation=control.VERSION, fingerprint=control.ENCODER_FINGERPRINT)))
    return path


def test_default_control_and_frozen_experiment_arguments(parent, tmp_path):
    common = ['--parent', str(parent), '--output', str(tmp_path/'run')]
    args = parse_args(common)
    assert (args.protocol, args.parents_per_routine, args.min_tactical_presentations, args.updates) == (
        'standard', 10_000, 1_106_690, None)
    historical = common + ['--replay', 'replay', '--tactical', 'labels', '--parent-sha256', 'sha']
    assert parse_args(historical).protocol == 'matched'
    assert parse_args(historical).updates == 1000
    fixed = parse_args(historical + ['--protocol', 'fixed-dose', '--parents-per-routine', '20',
                                     '--min-tactical-presentations', '1000'])
    assert fixed.protocol == 'fixed-dose' and fixed.updates is None
    with pytest.raises(SystemExit):
        parse_args(common + ['--updates', '1000'])


def test_training_checkpoint_publication_and_pass_through(parent, tmp_path, monkeypatch):
    replay = tmp_path/'replay.json'
    replay.write_text('{}')
    monkeypatch.setattr(control, 'REPLAY_SHA256', digest(replay))
    corpus = tmp_path/'corpus'
    def restore(archive, cache):
        assert archive == tmp_path/'archive' and cache is None
        return corpus
    monkeypatch.setattr(precomputed_curriculum, 'restore_curriculum', restore)
    monkeypatch.setattr(train_hartford_native, 'checked_dataset', lambda path: object())
    def stage(args, admission):
        assert args.protocol == 'control' and args.tactical == corpus/'packed/dataset.json'
        assert args.cutoff_source == corpus/'data/full/manifest.json'
        assert (args.seed, args.batch_size, args.tactical_batch_size, args.learning_rate) == (42, 256, 128, 3e-5)
        return SimpleNamespace(fixed_dose=True, checks=[control.UPDATES], protocol={'updates': control.UPDATES})
    monkeypatch.setattr(tactical_stage, 'BoundedStage', stage)
    def fit(args, *, admission, stage):
        assert args.tactical_weight == .2 and args.parent_sha256 == digest(parent)
        args.output.mkdir(exist_ok=True)
        model = args.output/'final.keras'
        model.write_bytes(b'pretrained')
        model.with_suffix('.manifest.json').write_bytes(args.parent.with_suffix('.manifest.json').read_bytes())
        metrics = dict(tactical=dict(family_macro=.7), replay=dict(cross_entropy=1.))
        checkpoint = dict(metrics, model_sha256=digest(model), manifest_sha256=digest(model.with_suffix('.manifest.json')),
                          model=model.name, update=control.UPDATES)
        (args.output/'result.json').write_text(json.dumps(dict(critic_unchanged=True, baseline=metrics,
                history=[checkpoint], updates=control.UPDATES)))
    monkeypatch.setattr(train_hartford_native, 'fit', fit)
    where = tmp_path/'training'
    args = parse_args(['--protocol','control','--parent', str(parent), '--output', str(where), '--replay', str(replay),
                       '--curriculum', str(tmp_path/'archive')])
    result = tactical_stage.run(args)
    assert result['pretraining_status'] == 'trained'
    selected = where/result['checkpoint']
    receipt = json.loads(selected.with_suffix('.pretraining.json').read_text())
    assert receipt == control.completion_receipt(digest(selected), digest(selected.with_suffix('.manifest.json')), digest(parent))
    assert tactical_stage.run(args) == result

    def unexpected(*args, **kwargs):
        pytest.fail('Already-trained checkpoint attempted to open datasets or train')
    monkeypatch.setattr(precomputed_curriculum, 'restore_curriculum', unexpected)
    monkeypatch.setattr(train_hartford_native, 'fit', unexpected)
    monkeypatch.setattr(train_hartford_native, 'checked_dataset', unexpected)
    passthrough = tmp_path/'passthrough'
    args = parse_args(['--protocol','control','--parent', str(selected), '--output', str(passthrough)])
    skipped = tactical_stage.run(args)
    assert tactical_stage.run(args) == skipped
    assert skipped['pretraining_status'] == 'already_pretrained' and skipped['winner']['update'] == 0
    assert digest(passthrough/skipped['checkpoint']) == digest(selected)
    assert json.loads((passthrough/'selected/policy.pretraining.json').read_text()) == receipt
    selected.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='receipt differs'):
        tactical_stage.run(parse_args(['--protocol','control','--parent', str(selected), '--output', str(passthrough)]))


def test_model_card_certifies_already_trained_descendant(parent, tmp_path):
    manifest = parent.with_suffix('.manifest.json')
    card = dict(checkpoint=parent.name, parent_sha256=control.PROMOTED_POLICY,
                files={parent.name: digest(parent), manifest.name: digest(manifest)})
    path = parent.parent/'base-model.json'
    path.write_text(json.dumps(card))
    result = tactical_stage.run(parse_args(['--protocol','control','--parent', str(parent), '--output', str(tmp_path/'run')]))
    assert result['pretraining_status'] == 'already_pretrained'
    card['files'][manifest.name] = 'another manifest'
    path.write_text(json.dumps(card))
    with pytest.raises(ValueError, match='registered model card'):
        tactical_stage.run(parse_args(['--protocol','control','--parent', str(parent), '--output', str(tmp_path/'run')]))


def test_raw_ppo_descendant_binds_origin_and_committed_weights(parent, tmp_path):
    root = tmp_path/'rl'
    where = root/'checkpoints/round-0001'
    where.mkdir(parents=True)
    model = where/'policy.keras'
    model.write_bytes(parent.read_bytes())
    manifest = model.with_suffix('.manifest.json')
    manifest.write_bytes(parent.with_suffix('.manifest.json').read_bytes())
    state = where/'state.json'
    state.write_text(json.dumps(dict(round=1, config=dict(parent='moved/policy.keras',
            parent_sha256=control.PROMOTED_POLICY, parent_manifest_sha256=control.PROMOTED_MANIFEST))))
    (root/'report.json').write_text(json.dumps({'checkpoints': {'1': {
        p.name:digest(p) for p in (model, manifest, state)}}}))
    receipt = control.prior_pretraining(model, digest(model), digest(manifest))
    assert receipt == control.completion_receipt(digest(model), digest(manifest), control.ENCODER_PARENT_SHA256)
    model.write_bytes(b'another checkpoint')
    with pytest.raises(ValueError, match='committed checkpoint'):
        control.prior_pretraining(model, digest(model), digest(manifest))


def test_only_unscored_sealed_labels_can_be_reused(tmp_path, monkeypatch):
    path = tmp_path/'packed.json'
    replay = dict(representation=control.VERSION, encoder=dict(fingerprint=control.ENCODER_FINGERPRINT))
    packed = dict(source_manifest_sha256=control.SOURCE_SHA256, checkpoint_sha256=control.ENCODER_PARENT_SHA256,
                  scored_partitions=[], representation=control.VERSION, encoder_fingerprint=control.ENCODER_FINGERPRINT)
    path.write_text(json.dumps(packed))
    monkeypatch.setattr(control, 'DATASET_SHA256', digest(path))
    control.admit_pack(path, packed, replay)
    for wrong in (dict(scored_partitions=['training']), dict(checkpoint_sha256='other'), dict(representation='old')):
        with pytest.raises(ValueError, match='sealed unscored'):
            control.admit_pack(path, dict(packed, **wrong), replay)
    path.write_text('changed')
    with pytest.raises(ValueError, match='sealed unscored'):
        control.admit_pack(path, packed, replay)
