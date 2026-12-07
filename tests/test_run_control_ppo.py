import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_control_ppo as launcher


def test_launch_keeps_frozen_source_and_opponent_on_resume(tmp_path, monkeypatch):
    bench, run = tmp_path / 'bench', tmp_path / 'run'
    alias = bench / 'base-models/control'
    promoted = alias.with_name('g')
    later = alias.with_name('h')
    for release in (promoted, later):
        release.mkdir(parents=True)
        (release / 'policy.keras').write_bytes(release.name.encode())
    alias.symlink_to(promoted)
    monkeypatch.setattr(launcher, 'resolve_control', lambda d, output, expected:
        ((m := d.resolve() / 'policy.keras'), launcher.sha(m), {}))
    monkeypatch.setattr(launcher, 'verify_model', lambda m, expected: None)
    parent, _, identity = launcher.starting_points(run, bench, None, None)
    assert parent.parent == promoted
    assert identity['supplement'] == launcher.SUPPLEMENT
    assert identity['blunder_metric'] == launcher.metric_identity()
    launcher.pin(run / 'launch.json', identity)
    alias.unlink()
    alias.symlink_to(later)
    assert launcher.starting_points(run, bench, None, None) == (parent, {}, identity)
    with pytest.raises(ValueError, match='saved launch'):
        launcher.starting_points(run, bench, later / 'policy.keras', None)
    legacy = dict(identity)
    del legacy['supplement']
    del legacy['blunder_metric']
    (run / 'launch.json').write_text(json.dumps(legacy))
    assert launcher.starting_points(run, bench, None, None)[2] == legacy
    (run / 'launch.json').write_text(json.dumps(dict(identity, supplement='different release')))
    with pytest.raises(ValueError, match='saved launch'):
        launcher.starting_points(run, bench, None, None)


def test_standard_stage_then_native_ppo_then_weighted_endpoint(tmp_path, monkeypatch, capsys):
    bench, root = tmp_path / 'bench', tmp_path / 'new-experiment'
    engine = bench / launcher.NATIVE_PROJECT
    engine.mkdir(parents=True)
    parent = tmp_path / 'imitation.keras'
    parent.write_bytes(b'imitation')
    identity = dict(parent=str(parent), parent_sha256=launcher.sha(parent),
                    opponent_release=str(tmp_path / 'g'), opponent_sha256='frozen-g')
    contract = dict(completed=True, archive_receipt_sha256='archive', dataset_sha256='dataset',
                    manifest_sha256=launcher.MANIFEST, parent_sha256='e', policy_sha256='g', updates=9825)
    launcher.pin(bench / launcher.PROMOTED_STAGE, contract)
    gate = bench / 'gate.json'
    gate.write_text('{}')
    recipe = {'config': {}, 'runtime': {}, 'source': {}}
    monkeypatch.setattr(launcher, 'starting_points', lambda *a: (parent, recipe, identity))
    monkeypatch.setattr(launcher, 'check_files', lambda *a: None)
    monkeypatch.setattr(launcher, 'verified_gate', lambda *a, **kwargs: gate)
    monkeypatch.setattr(launcher, 'check_recipe', lambda *a: None)
    monkeypatch.setattr(launcher, 'verify_model', lambda path, expected: None)
    monkeypatch.setattr(launcher, 'committed', lambda run, n, expected: (run / 'completion.json').exists())

    scripts = ModuleType('scripts')
    scripts.run_hartford_experiment_e = SimpleNamespace(PROJECT=engine, B_FINAL='runtime', audit=lambda c: {},
        training_arguments=lambda bench, run, diagnostic, smoke: [
            '--intermediate-rewards', 'universal', '--parent', 'historical-d', '--parent-sha256', 'd',
            '--universal-reward-diagnostic', str(diagnostic), '--output', str(run)],
        environment=lambda: {'PYTHONPATH': 'incorrect-old-path'})
    parser = argparse.ArgumentParser()
    for name in ('intermediate-rewards', 'parent', 'parent-sha256', 'universal-reward-diagnostic', 'output'):
        parser.add_argument('--' + name)
    examples = ModuleType('examples')
    examples.train_native_ppo = SimpleNamespace(PROJECT=engine, source_pins=lambda **k: launcher.ENGINE_CHANGES,
        parser=lambda: parser, staged_environment=lambda opts: None, runtime_receipt=lambda c: {})
    native = ModuleType('patchwork_automaton.replay.native_ppo_experiment')
    native.configuration = lambda opts, history: dict(rounds=50)
    for name, module in [('scripts', scripts), ('examples', examples), (native.__name__, native)]:
        monkeypatch.setitem(sys.modules, name, module)
    args = SimpleNamespace(run_root=root, bench=bench, engine_project=None, parent=parent, parent_sha256=None,
                           curriculum=None, curriculum_cache=None, replay=None, check_only=True)
    calls = []
    stage = root / 'supervised'
    selected = stage / 'selected/policy.keras'

    def execute(cmd, *, cwd, env, **kwargs):
        calls.append(cmd)
        if 'examples.train_tactical_stage' in cmd:
            assert cwd == launcher.PROJECT and cmd[cmd.index('--parent')+1] == str(parent)
            selection = dict(status='selected', pretraining_status='trained', checkpoint='selected/policy.keras',
                             parent_sha256=identity['parent_sha256'],
                             winner=dict(update=9825, model_sha256='trained', manifest_sha256=launcher.MANIFEST))
            launcher.pin(stage / 'selection.json', selection)
            launcher.pin(selected.with_suffix('.pretraining.json'),
                         dict(contract, policy_sha256='trained', parent_sha256=identity['parent_sha256']))
        elif 'examples.train_native_ppo' in cmd:
            assert cwd == engine and env['PYTHONPATH'].split(os.pathsep) == [str(engine / 'src'), str(engine)]
            assert cmd[cmd.index('--parent')+1] == str(selected)
            assert cmd[cmd.index('--parent-sha256')+1] == 'trained'
            assert cmd[cmd.index('--intermediate-rewards')+1] == 'universal'
            assert cmd[cmd.index('--universal-reward-diagnostic')+1] == str(gate)
            launcher.pin(root / 'rl/completion.json', dict(endpoint={'policy.keras': 'round-50'}))
        else:
            assert 'evaluate_control_curriculum.py' in cmd[2] and cmd[cmd.index('--games')+1] == '1000'
            assert cmd[cmd.index('--control-sha256')+1] == 'frozen-g'
            assert cmd[cmd.index('--checkpoint-sha256')+1] == 'round-50'
    monkeypatch.setattr(launcher.subprocess, 'run', execute)
    launcher.run(args)
    assert json.loads(capsys.readouterr().out)['pretraining_selection'] == 'pending'
    assert not root.exists() and not calls
    assert not (bench / launcher.LATEST_METRICS_RUN).exists()
    args.check_only = False
    launcher.run(args)
    assert len(calls) == 3
    assert launcher.read(bench / launcher.LATEST_METRICS_RUN) == {'run_root': str(root)}
    args.check_only = True
    launcher.run(args)
    assert json.loads(capsys.readouterr().out)['selected_sha256'] == 'trained'
    for field, changed in [('dataset_sha256', 'other-data'), ('archive_receipt_sha256', 'other-archive'), ('updates', 12)]:
        sidecar = selected.with_suffix('.pretraining.json')
        original = sidecar.read_bytes()
        sidecar.write_text(json.dumps(dict(launcher.read(sidecar), **{field: changed})))
        with pytest.raises(ValueError, match='registered curriculum'):
            launcher.run(args)
        sidecar.write_bytes(original)
    args.check_only = False
    launcher.run(args)
    assert len(calls) == 4 and 'evaluate_control_curriculum.py' in calls[-1][2]


def test_selected_checkpoint_binds_both_curriculum_receipts(tmp_path, monkeypatch):
    stage = tmp_path / 'supervised'
    model = stage / 'selected/policy.keras'
    model.parent.mkdir(parents=True)
    model.write_bytes(b'ETB-trained checkpoint')
    model_sha = launcher.sha(model)
    standard = dict(completed=True, archive_receipt_sha256='g-archive', dataset_sha256='g-pack',
        manifest_sha256=launcher.MANIFEST, parent_sha256='e', policy_sha256='g', updates=9825)
    spec = dict(dataset_sha256='supplement-pack', source_manifest_sha256='supplement-source', updates=48)
    extra = dict(spec, parent_sha256='g')
    receipt = dict(standard, policy_sha256=model_sha, supplement=extra)
    selection = dict(status='selected', pretraining_status='trained', checkpoint='selected/policy.keras',
        parent_sha256='g', supplement=extra, winner=dict(update=48, model_sha256=model_sha, manifest_sha256=launcher.MANIFEST))
    launcher.pin(stage / 'selection.json', selection)
    sidecar = model.with_suffix('.pretraining.json')
    launcher.pin(sidecar, receipt)
    monkeypatch.setattr(launcher, 'verify_model', lambda p, h: None)
    assert launcher.selected_checkpoint(stage, 'g', standard, spec) == (model, model_sha)
    for field in ('dataset_sha256', 'source_manifest_sha256', 'updates', 'parent_sha256'):
        sidecar.write_text(json.dumps(dict(receipt, supplement=dict(extra, **{field:'different'}))))
        with pytest.raises(ValueError, match='registered curriculum'):
            launcher.selected_checkpoint(stage, 'g', standard, spec)
    sidecar.write_text(json.dumps(standard))
    with pytest.raises(ValueError, match='registered curriculum'):
        launcher.selected_checkpoint(stage, 'g', standard, spec)
