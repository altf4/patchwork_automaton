"""Restore the archived Control curriculum for fixed-dose policy pretraining."""

import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from .tactical_cutoff import cutoff_training_counts


ARCHIVE_SHA256 = '1ee0ba955b7be124b8cca32b9f45c0d4850a2e12c94f9ed687577efb58ec8fe6'
DATASET_SHA256 = 'f3cb5c5328e05268f13f9162ef1b9887880a574e2293cbc641f3beb8e9d4fc41'
SOURCE_SHA256 = 'f0c1f082db103cb546160ef86d221f619c6af24ff72697d207904f5fa1c75e39'
ENCODER_PARENT_SHA256 = 'eaca3a61820373b32fa03c23dd661b01d38fe33e828bf87399777477c625de02'
ENCODER_FINGERPRINT = '39fa9c6a597eba1c7fd862056541305ad64e4258790d1dc106b457fef3e73499'

_ARCHIVE = Path('replays/numpy/experiment-g-curriculum-10x-seed43')
_POSITION_MEMBERS = {'data/cutoff.json', 'data/full/manifest.json', 'data/full/coverage.json',
                     'data/full/puzzles.jsonl'}


def _locate_archive():
    cwd = Path.cwd()
    roots = (cwd, *cwd.parents, *Path(__file__).resolve().parents, Path.home() / 'Code/mtgo-bot')
    for root in dict.fromkeys(roots):
        if (root / _ARCHIVE / 'archive.json').is_file():
            return root / _ARCHIVE
    raise FileNotFoundError(f'Could not find {_ARCHIVE}/archive.json. Supply the curriculum archive directory.')


def _extract(path, target, inventory):
    with path.open('rb') as payload:
        if (os.fstat(payload.fileno()).st_size != inventory['bytes']
                or hashlib.file_digest(payload, 'sha256').hexdigest() != inventory['sha256']):
            raise ValueError(f'Curriculum archive checksum differs: {path}')
        payload.seek(0)
        positions = path.name == 'positions.tar.gz'
        seen = set()
        with tarfile.open(fileobj=payload, mode='r|gz', bufsize=256 * 1024) as tape:
            for entry in tape:
                member = PurePosixPath(entry.name)
                if (not entry.isreg() or member.as_posix() != entry.name or member.is_absolute()
                        or '..' in member.parts or entry.name in seen
                        or (positions and entry.name not in _POSITION_MEMBERS)
                        or (not positions and (len(member.parts) < 2 or member.parts[0] != 'packed'))):
                    raise ValueError(f'Unexpected curriculum archive member: {entry.name}')
                seen.add(entry.name)
                # The trainer uses packed arrays. Keep the raw positions in their published archive.
                if entry.name == 'data/full/puzzles.jsonl':
                    continue
                destination = target / member
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tape.extractfile(entry) as source, destination.open('xb') as output:
                    shutil.copyfileobj(source, output, length=256 * 1024)
        if len(seen) != inventory['files'] or (positions and seen != _POSITION_MEMBERS):
            raise ValueError(f'Incomplete curriculum archive: {path}')


def _verify_cache(cache, receipt):
    with (cache / 'packed/dataset.json').open('rb') as packed:
        if hashlib.file_digest(packed, 'sha256').hexdigest() != DATASET_SHA256:
            raise ValueError(f'Packed curriculum manifest checksum differs: {cache}')
    quotas, cutoff = cutoff_training_counts(
        cache / 'data/full/manifest.json', receipt['families'],
        receipt['original_training_target'] // len(receipt['families']), source_sha256=SOURCE_SHA256)
    if quotas != receipt['training_by_family'] or cutoff != receipt['cutoff_sha256']:
        raise ValueError(f'Curriculum generation cutoff differs from the archive: {cache}')


def restore_curriculum(archive_dir: Path | None = None, cache_dir: Path | None = None) -> Path:
    """Return a verified, atomically published cache containing packed/ and data/."""
    archive = Path(archive_dir).resolve() if archive_dir is not None else _locate_archive()
    published = (archive / 'archive.json').read_bytes()
    if hashlib.sha256(published).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f'Curriculum archive receipt checksum differs: {archive}')
    receipt = json.loads(published)
    if (receipt['dataset_sha256'], receipt['source_manifest_sha256'], receipt['checkpoint_sha256'],
            receipt['encoder_fingerprint']) != (DATASET_SHA256, SOURCE_SHA256, ENCODER_PARENT_SHA256, ENCODER_FINGERPRINT):
        raise ValueError(f'Curriculum provenance differs from the registered Control corpus: {archive}')

    cache = Path(cache_dir).resolve() if cache_dir is not None else archive / 'training-cache'
    cache.parent.mkdir(parents=True, exist_ok=True)
    with (cache.parent / f'.{cache.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.exists():
            if (cache / 'archive.sha256').read_text().strip() != ARCHIVE_SHA256:
                raise ValueError(f'Curriculum cache belongs to another archive: {cache}')
            _verify_cache(cache, receipt)
            return cache
        with tempfile.TemporaryDirectory(prefix=f'.{cache.name}-', dir=cache.parent) as tmp:
            staging = Path(tmp) / 'cache'
            staging.mkdir()
            for name in ('positions.tar.gz', 'packed.tar.gz'):
                _extract(archive / name, staging, receipt['archives'][name])
            _verify_cache(staging, receipt)
            (staging / 'archive.sha256').write_text(ARCHIVE_SHA256 + '\n')
            staging.rename(cache)
    return cache
