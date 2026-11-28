"""Verify the frozen Experiment E universal-scorer admission used for curriculum PPO."""
import hashlib
import json
from pathlib import Path


# The E trainer records this exact receipt in its accepted training manifest.
GATE_SHA256 = '5f544bc9b7e092e95874f2971b33f32ced1b06bae9b9bc02273129faa7e182c9'


def _verify(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Experiment E admission digest differs: {path}')


def verified_gate(bench, project, *, runtime):
    """Bind E's original diagnostic evidence to the scorer and native runtime in use.

    The frozen E trainer also recalculates its measured launch checks before any
    universal-reward training. The new learner and evaluation opponent have their
    own independent checkpoint pins.
    """
    root = Path(bench) / 'hartford-experiment-e-20261127' / 'diagnostics'
    path = (root / 'gate.json').resolve(strict=True)
    _verify(path, GATE_SHA256)
    gate = json.loads(path.read_bytes())
    for filename, field in (('protocol.json', 'protocol_sha256'), ('coverage.json', 'coverage_sha256'),
                            ('benchmark/report.json', 'benchmark_sha256')):
        _verify(root / filename, gate[field])
    package = Path(project) / 'src' / 'patchwork_automaton'
    _verify(package / 'replay' / 'universal_rewards.py', gate['scorer_sha256'])
    _verify(package / 'data' / 'arena-activation-semantics.json.gz', gate['activation_semantics_sha256'])

    # The original diagnostic records absolute paths on Raytracer. Match the
    # files themselves so relocated copies of the same runtime remain valid.
    runtime = Path(runtime)
    tested = json.loads((root / 'protocol.json').read_bytes())['runtime']
    for filename, field in (('librustmage.so', 'library_sha256'), ('python/rustmage.py', 'binding_sha256'),
                            ('libpatchwork_replay_converter.so', 'encoder_library_sha256'),
                            ('data/observation-schema.txt', 'schema_sha256')):
        _verify(runtime / filename, tested[field])
    pin = json.loads((runtime / 'runtime-pin.json').read_bytes())
    if (pin['revision'], pin['schema']) != (tested['revision'], tested['observation_schema']):
        raise ValueError('Experiment E diagnostic runtime revision or observation schema differs')
    return path
