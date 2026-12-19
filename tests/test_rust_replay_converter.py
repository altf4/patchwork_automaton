"""Independent captured-source parity for the standalone converter."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def converter(tmp_path_factory):
    binary = Path(os.environ.get('PATCHWORK_REPLAY_CONVERTER',
        ROOT/'.local/replay-converter-target/release/patchwork-replay-converter'))
    if not binary.exists():
        pytest.skip('Build the standalone Rust converter with scripts/build-replay-converter.py')
    root = tmp_path_factory.mktemp('rust-replay-parity')
    fixture = json.loads((ROOT/'tests/fixtures/arena-choice-semantics.json').read_bytes())
    (root/'mapping.json').write_text(json.dumps(fixture['mapping']))
    with gzip.open(root/'arena-card-map.json.gz', 'wt') as output:
        json.dump(fixture['mapping'], output)
    script('export-replay-converter-config.py').export(root, root/'encoder.json')
    captures = []
    for name, item in fixture['rows'].items():
        row = dict(item['row'], observation=0, prompt=0)
        path = root/(name+'.json')
        path.write_text(json.dumps(dict(responses=[row], observations=[item['observation']],
                                       prompts=[item['prompt']])))
        captures.append(path)
    return binary, root, captures


def test_captured_counter_and_mode_projection_matches_all_reference_features(converter):
    binary, root, captures = converter
    result = script('check-rust-replay-parity.py').check(binary, root/'encoder.json',
                                                        root/'mapping.json', captures)
    assert result['success'] and result['captures'] == 6
    assert result['informative'] == 4 and result['atomic'] == 12


def test_build_consumes_concatenated_gzip_members_and_writes_numpy(converter):
    binary, root, captures = converter
    # Each gzip member contains a distinct ledger row, like the full native
    # archive. A single-member decoder silently loses the later captures.
    source = root/'source'; source.mkdir()
    config = json.loads((root/'encoder.json').read_text())
    with gzip.open(source/'arena-card-map.json.gz', 'wt') as f:
        json.dump(json.loads((root/'mapping.json').read_text()), f)
    offset = 0
    with (source/'arena-native-replays.jsonl.gz').open('wb') as archive:
        for i, path in enumerate(captures):
            doc = json.loads(path.read_text())
            payload = gzip.compress(json.dumps(doc).encode())
            archive.write(payload)
            row = dict(index=i, records=1, archive_offset=offset,
                       archive_bytes=len(payload), sha256='fixture')
            with gzip.open(source/'captures.jsonl.gz', 'at') as ledger:
                ledger.write(json.dumps(row)+'\n')
            offset += len(payload)
    (source/'dataset.json').write_text(json.dumps(dict(decision_schema='arena-native-replays-v2', captures=6)))
    np.save(source/'capture_partitions.npy', np.zeros(6, np.uint8))
    target = root/'packed'
    args = [str(binary), 'build', str(root/'encoder.json'), str(source), str(target),
            '--workers', '2', '--reserve-gib', '0',
            '--code-root', str(ROOT/'native/replay-converter')]
    subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True)
    manifest_path = target/'dataset.json'
    first_bytes = manifest_path.read_bytes()
    manifest = json.loads(first_bytes)
    assert manifest['counts']['captures'] == manifest['counts']['responses'] == 6
    assert manifest['encoder']['fingerprint'] == config['encoder']['fingerprint']
    assert manifest['producer']['language'] == 'Rust'
    for shard in manifest['shards']:
        for name, info in shard['files'].items():
            array = np.load(target/shard['path']/name, allow_pickle=False)
            assert list(array.shape) == info['shape'] and str(array.dtype) == info['dtype']
    subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True)
    assert manifest_path.read_bytes() == first_bytes
    shard = manifest['shards'][0]
    path = target/shard['path']/'positive.npy'
    with path.open('ab') as changed:
        changed.write(b'changed')
    failed = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert failed.returncode != 0 and 'Existing shard changed' in failed.stderr
