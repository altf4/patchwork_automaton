import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import pytest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, bytes):
        value = (json.dumps(value) + '\n').encode()
    path.write_bytes(value)
    return hashlib.sha256(value).hexdigest()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import archive_control_curriculum as a
    root = tmp_path / 'run'
    library = tmp_path / 'datasets' / 'experiment-g'
    quotas = dict(training=2, validation=1, test=1)
    monkeypatch.setattr(a, 'ROUTINES', 1)
    monkeypatch.setattr(a, 'QUOTAS', quotas)
    write(root / 'protocol.json', dict(experiment='Experiment G', starting_checkpoint='Control', families=1,
          control_sha256='frozen', seed=43, holdout_card_seed=3, **{p+'_per_routine':n for p,n in quotas.items()}))
    full = root / 'data/full'
    puzzles = write(full / 'puzzles.jsonl', b'{"saved":"solution"}\n' * 4)
    coverage = write(full / 'coverage.json', dict(independent_parents_by_family_partition={
        f'combat/{k}': n for k,n in quotas.items()}))
    source = write(full / 'manifest.json', dict(records=4, independent_parents=4, records_file='puzzles.jsonl',
                   records_sha256=puzzles, coverage_sha256=coverage, seed=43, runtime={'revision':'pinned'},
                   production={'stage':'full'}, challenge={'families':['combat'], 'quotas':quotas}))
    packed = root / 'packed'
    shards = []
    for p,n in quotas.items():
        folder = packed / (p + '-0001')
        tensor = write(folder / 'family.npy', b'fixture array')
        meta = write(folder / 'row-metadata.jsonl', b'{"family":"combat"}\n' * n)
        shards.append(dict(partition=p, path=folder.name, samples=n, files={'family.npy':tensor},
                           row_metadata_sha256=meta))
    write(packed / 'scores.jsonl', b'')
    write(packed / 'dataset.json', dict(source_manifest_sha256=source, checkpoint_sha256='frozen',
          runtime={'revision':'pinned'}, families=['combat'], encoder_fingerprint='encoder', shards=shards))
    return a, root, library


def test_roundtrip_and_resume_after_packing(corpus):
    a, root, library = corpus
    packed = root / 'packed'
    packed.rename(root / '.packing')
    with pytest.raises(FileNotFoundError):
        a.save(root, library)
    positions = library / 'positions.tar.gz'
    first_time = positions.stat().st_mtime_ns
    assert not (library / 'archive.json').exists()
    (root / '.packing').rename(packed)
    receipt = a.save(root, library)
    assert receipt == a.save(root, library)
    assert positions.stat().st_mtime_ns == first_time
    assert receipt == json.loads((library / 'archive.json').read_bytes())
    assert receipt['positions'] == a.QUOTAS
    sums = dict(line.split('  ')[::-1] for line in (library / 'SHA256SUMS').read_text().splitlines())
    for name, subtree in [('positions.tar.gz', 'data/full'), ('packed.tar.gz', 'packed')]:
        assert a.file_digest(library/name) == receipt['archives'][name]['sha256'] == sums[name]
        with tarfile.open(library / name) as tar:
            assert set(tar.getnames()) == {p.relative_to(root).as_posix() for p in (root/subtree).rglob('*') if p.is_file()}
            for member in tar:
                assert tar.extractfile(member).read() == (root/member.name).read_bytes()


def test_rejects_missing_members_corruption_and_wrong_dataset(corpus):
    a, root, library = corpus
    p = root / 'packed/test-0001/row-metadata.jsonl'
    p.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Source checksum differs'):
        a.save(root, library)
    assert (library / 'positions.tar.gz').is_file() and not (library / 'packed.tar.gz').exists()
    assert not (library / 'archive.json').exists()
    p.unlink()
    with pytest.raises(ValueError, match='File inventory differs'):
        a.save(root, library)
    ds = root / 'packed/dataset.json'
    d = json.loads(ds.read_bytes())
    d['source_manifest_sha256'] = 'unrelated'
    write(ds, d)
    with pytest.raises(ValueError, match='differs from the procedural corpus'):
        a.save(root, library)
    m = root / 'data/full/manifest.json'
    d = json.loads(m.read_bytes())
    d['independent_parents'] -= 1
    write(m, d)
    with pytest.raises(ValueError, match='quotas'):
        a.save(root, library)


def test_detects_damaged_compression_trailer_on_reverification(corpus):
    a, root, library = corpus
    a.save(root, library)
    archive = library / 'packed.tar.gz'
    original = archive.read_bytes()
    archive.write_bytes(original[:-1])
    with pytest.raises((EOFError, gzip.BadGzipFile)):
        a.save(root, library)


def test_cutoff_archive_preserves_actual_counts_and_seal(corpus):
    a, root, library = corpus
    full = root/'data/full'
    cutoff = dict(format='tactical-curriculum-cutoff-v1', protocol_sha256='generator-hash',
                  highest_record_id=3, training_by_family={'combat':1}, validation_per_family=1, test_per_family=1)
    seal = root/'data/cutoff.json'
    seal_hash = write(seal, cutoff)
    manifest = json.loads((full/'manifest.json').read_bytes())
    manifest.update(records=3, independent_parents=3,
                    records_sha256=write(full/'puzzles.jsonl', b'{"saved":"solution"}\n'*3))
    manifest['challenge']['training_by_family'] = {'combat':1}
    manifest['production'].update(cutoff_sha256=seal_hash, protocol_sha256='generator-hash')
    coverage = json.loads((full/'coverage.json').read_bytes())
    coverage['independent_parents_by_family_partition']['combat/training'] = 1
    manifest['coverage_sha256'] = write(full/'coverage.json', coverage)
    dataset = root/'packed/dataset.json'
    packed = json.loads(dataset.read_bytes())
    packed['source_manifest_sha256'] = write(full/'manifest.json', manifest)
    write(dataset, packed)
    result = a.save(root, library)
    assert result['positions']==dict(training=1, validation=1, test=1)
    assert result['training_by_family']=={'combat':1} and result['original_training_target']==2
    assert result['cutoff_sha256']==seal_hash
    with tarfile.open(library/'positions.tar.gz') as tar:
        assert tar.extractfile('data/cutoff.json').read()==seal.read_bytes()
    write(seal, dict(cutoff, highest_record_id=4))
    with pytest.raises(ValueError, match='differs from its generation cutoff'):
        a.save(root, library)


def test_unequal_training_requires_an_explicit_seal(corpus):
    a, root, library = corpus
    path = root/'data/full/manifest.json'
    manifest = json.loads(path.read_bytes())
    manifest['challenge']['training_by_family'] = {'combat':1}
    write(path, manifest)
    with pytest.raises(FileNotFoundError, match='cutoff.json'):
        a.save(root, library)
