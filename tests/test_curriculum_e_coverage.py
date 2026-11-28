"""The original universal-reward evidence must match the active scorer and native runtime."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import curriculum_e_coverage as coverage


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def admission(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    package = project / 'src/patchwork_automaton'
    runtime = tmp_path / 'relocated-runtime'
    diag = tmp_path / 'hartford-experiment-e-20261127/diagnostics'
    tested = dict(revision='frozen', observation_schema=227, library='/original/runtime/librustmage.so')
    for name, field in (('librustmage.so', 'library_sha256'), ('python/rustmage.py', 'binding_sha256'),
                        ('libpatchwork_replay_converter.so', 'encoder_library_sha256'),
                        ('data/observation-schema.txt', 'schema_sha256')):
        tested[field] = write(runtime / name, name.encode())
    write(runtime / 'runtime-pin.json', b'{"revision":"frozen","schema":227}')
    gate = dict(protocol_sha256=write(diag / 'protocol.json', json.dumps(dict(runtime=tested)).encode()),
                coverage_sha256=write(diag / 'coverage.json', b'{"status":"complete"}'),
                benchmark_sha256=write(diag / 'benchmark/report.json', b'{}'),
                scorer_sha256=write(package / 'replay/universal_rewards.py', b'frozen scorer'),
                activation_semantics_sha256=write(package / 'data/arena-activation-semantics.json.gz', b'semantics'))
    path = diag / 'gate.json'
    monkeypatch.setattr(coverage, 'GATE_SHA256', write(path, json.dumps(gate).encode()))
    return tmp_path, project, runtime, path


def test_relocated_copy_of_frozen_runtime(admission):
    bench, project, runtime, path = admission
    assert coverage.verified_gate(bench, project, runtime=runtime) == path.resolve()


@pytest.mark.parametrize(('root', 'file'), [
    ('diagnostic', 'gate.json'),
    ('diagnostic', 'coverage.json'),
    ('diagnostic', 'benchmark/report.json'),
    ('diagnostic', 'protocol.json'),
    ('project', 'src/patchwork_automaton/replay/universal_rewards.py'),
    ('project', 'src/patchwork_automaton/data/arena-activation-semantics.json.gz'),
    ('runtime', 'python/rustmage.py'),
    ('runtime', 'librustmage.so'),
    ('runtime', 'libpatchwork_replay_converter.so'),
    ('runtime', 'data/observation-schema.txt'),
])
def test_modified_evidence_or_active_implementation_is_rejected(admission, root, file):
    bench, project, runtime, gate = admission
    path = dict(diagnostic=gate.parent, project=project, runtime=runtime)[root] / file
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='admission digest differs'):
        coverage.verified_gate(bench, project, runtime=runtime)


@pytest.mark.parametrize('pin', [dict(revision='changed', schema=227), dict(revision='frozen', schema=226)])
def test_runtime_revision_and_schema_are_bound(admission, pin):
    bench, project, runtime, _ = admission
    (runtime / 'runtime-pin.json').write_text(json.dumps(pin))
    with pytest.raises(ValueError, match='runtime revision or observation schema differs'):
        coverage.verified_gate(bench, project, runtime=runtime)
