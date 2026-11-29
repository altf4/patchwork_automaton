import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from patchwork_automaton.replay import precomputed_curriculum as curriculum


def document(value):
    return json.dumps(value, sort_keys=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def publish(tmp_path, monkeypatch):
    def create(extra_member=None):
        library = tmp_path / curriculum._ARCHIVE
        library.mkdir(parents=True)
        counts = {'combat': 1}
        quotas = dict(training=2, validation=1, test=1)
        cutoff = document(dict(format='tactical-curriculum-cutoff-v1', protocol_sha256='protocol',
                               training_by_family=counts, highest_record_id=3, validation_per_family=1,
                               test_per_family=1))
        coverage = document({'independent_parents_by_family_partition': {f'combat/{p}': 1 for p in quotas}})
        source = document(dict(challenge=dict(families=['combat'], training_by_family=counts, purpose='coverage',
                                              quotas=quotas),
                               production=dict(stage='full', protocol_sha256='protocol', cutoff_sha256=digest(cutoff)),
                               independent_parents=3, records=3, coverage_sha256=digest(coverage)))
        packed = document(dict(source_manifest_sha256=digest(source), checkpoint_sha256=curriculum.ENCODER_PARENT_SHA256,
                               encoder_fingerprint=curriculum.ENCODER_FINGERPRINT))
        entries = {'positions.tar.gz': {'data/full/manifest.json': source, 'data/full/coverage.json': coverage,
                                       'data/cutoff.json': cutoff, 'data/full/puzzles.jsonl': b'raw positions'},
                   'packed.tar.gz': {'packed/dataset.json': packed, 'packed/training-0/family.npy': b'training array'}}
        if extra_member:
            entries['packed.tar.gz'][extra_member.name] = extra_member
        inventory = {}
        for name, members in entries.items():
            with tarfile.open(library / name, 'w:gz') as tar:
                for path, payload in members.items():
                    if isinstance(payload, tarfile.TarInfo):
                        tar.addfile(payload)
                    else:
                        info = tarfile.TarInfo(path)
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))
            data = (library / name).read_bytes()
            inventory[name] = dict(bytes=len(data), files=len(members), sha256=digest(data))
        receipt = document(dict(archives=inventory, training_by_family=counts, original_training_target=2,
                                families=['combat'], dataset_sha256=digest(packed), source_manifest_sha256=digest(source),
                                checkpoint_sha256=curriculum.ENCODER_PARENT_SHA256, cutoff_sha256=digest(cutoff),
                                encoder_fingerprint=curriculum.ENCODER_FINGERPRINT))
        (library / 'archive.json').write_bytes(receipt)
        for key, data in [('ARCHIVE_SHA256', receipt), ('DATASET_SHA256', packed), ('SOURCE_SHA256', source)]:
            monkeypatch.setattr(curriculum, key, digest(data))
        return library
    return create


def test_concurrent_restore_then_hot_cache_without_tarballs(publish, tmp_path, monkeypatch):
    archive = publish()
    workspace = tmp_path / 'worktree'
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: curriculum.restore_curriculum(), range(2)))
    root = archive / 'training-cache'
    assert results == [root, root]
    assert (root / 'packed/training-0/family.npy').read_bytes() == b'training array'
    assert not (root / 'data/full/puzzles.jsonl').exists()
    for path in archive.glob('*.tar.gz'):
        path.unlink()
    assert curriculum.restore_curriculum(archive) == root
    (root / 'data/full/coverage.json').write_text('{}')
    with pytest.raises(ValueError, match='coverage'):
        curriculum.restore_curriculum(archive)


def test_refuses_changed_archive_and_resumes_after_repair(publish, tmp_path):
    archive = publish()
    cache = tmp_path / 'elsewhere/cache'
    packed = archive / 'packed.tar.gz'
    original = packed.read_bytes()
    packed.write_bytes(original[::-1])
    with pytest.raises(ValueError, match='checksum differs'):
        curriculum.restore_curriculum(archive, cache)
    assert not cache.exists()
    packed.write_bytes(original)
    assert curriculum.restore_curriculum(archive, cache) == cache
    receipt = archive / 'archive.json'
    receipt.write_bytes(receipt.read_bytes() + b' ')
    with pytest.raises(ValueError, match='receipt checksum differs'):
        curriculum.restore_curriculum(archive, cache)


@pytest.mark.parametrize('unsafe', ['traversal', 'symlink'])
def test_refuses_unsafe_members_before_publication(publish, tmp_path, unsafe):
    entry = tarfile.TarInfo('packed/../../escape' if unsafe == 'traversal' else 'packed/link')
    if unsafe == 'symlink':
        entry.type = tarfile.SYMTYPE
        entry.linkname = '/tmp'
    archive = publish(entry)
    cache = tmp_path / 'cache'
    with pytest.raises(ValueError, match='Unexpected curriculum archive member'):
        curriculum.restore_curriculum(archive, cache)
    assert not cache.exists()
