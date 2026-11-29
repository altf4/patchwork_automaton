"""Preserve Experiment G's verified positions and native training arrays for reuse."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time


ROUTINES = 38
QUOTAS = {'training': 10_000, 'validation': 100, 'test': 100}
CHUNK = 1024 * 1024


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b''):
        h.update(block)
    return h.hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return digest(stream)


def read_manifest(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def wait_for(path, wait):
    if wait and not path.exists():
        print(f'Waiting for {path}', flush=True)
        while not path.exists():
            time.sleep(30)
    if not path.is_file():
        raise FileNotFoundError(path)


def cutoff_counts(cutoff, families, quotas):
    training = cutoff.get('training_by_family')
    if (cutoff.get('format') != 'tactical-curriculum-cutoff-v1' or not isinstance(training, dict)
            or set(training) != set(families)
            or any(type(n) is not int or not 0 < n <= quotas['training'] for n in training.values())
            or cutoff.get('validation_per_family') != quotas['validation']
            or cutoff.get('test_per_family') != quotas['test']):
        raise ValueError('The generation cutoff disagrees with the registered routines or quotas')
    counts = {f: dict(quotas, training=n) for f, n in training.items()}
    if (type(cutoff.get('highest_record_id')) is not int
            or cutoff['highest_record_id'] < sum(sum(parts.values()) for parts in counts.values())):
        raise ValueError('The generation cutoff has an invalid ledger boundary')
    return counts


def published_counts(root, manifest):
    challenge, production = manifest['challenge'], manifest['production']
    families, quotas = challenge['families'], challenge['quotas']
    path = root / 'data/cutoff.json'
    if path.exists() or 'training_by_family' in challenge or 'cutoff_sha256' in production:
        cutoff, checksum = read_manifest(path)
        counts = cutoff_counts(cutoff, families, quotas)
        if (checksum != production.get('cutoff_sha256')
                or cutoff['protocol_sha256'] != production['protocol_sha256']
                or cutoff['training_by_family'] != challenge.get('training_by_family')):
            raise ValueError('The published corpus differs from its generation cutoff')
    else:
        counts = {f: dict(quotas) for f in families}
    if manifest['independent_parents'] != sum(sum(parts.values()) for parts in counts.values()):
        raise ValueError('The published procedural corpus disagrees with its quotas')
    return counts


def source_files(root, protocol):
    directory = root / 'data/full'
    manifest, checksum = read_manifest(directory / 'manifest.json')
    coverage, coverage_hash = read_manifest(directory / 'coverage.json')
    families = manifest['challenge']['families']
    counts = published_counts(root, manifest)
    expected = {f'{f}/{part}': n for f, parts in counts.items() for part, n in parts.items()}
    if (protocol['experiment'] != 'Experiment G' or protocol['starting_checkpoint'] != 'Control'
            or protocol['families'] != ROUTINES or len(families) != ROUTINES or len(set(families)) != ROUTINES
            or {k: protocol[k + '_per_routine'] for k in QUOTAS} != QUOTAS
            or manifest['production']['stage'] != 'full' or manifest['seed'] != protocol['seed']
            or manifest['challenge']['quotas'] != QUOTAS or manifest['records_file'] != 'puzzles.jsonl'
            or manifest['records'] != sum(expected.values()) or manifest['independent_parents'] != manifest['records']
            or coverage['independent_parents_by_family_partition'] != expected or coverage_hash != manifest['coverage_sha256']):
        raise ValueError('Published procedural corpus differs from the Experiment G quotas or provenance')
    return manifest, {'manifest.json': checksum, 'coverage.json': coverage_hash,
                      'puzzles.jsonl': manifest['records_sha256']}, counts


def packed_files(directory, protocol, manifest, manifest_sha):
    packed, checksum = read_manifest(directory / 'dataset.json')
    if (packed['source_manifest_sha256'] != manifest_sha or packed['runtime'] != manifest['runtime']
            or packed['checkpoint_sha256'] != protocol['control_sha256']
            or sorted(packed['families']) != sorted(manifest['challenge']['families'])
            or not packed['encoder_fingerprint'] or {s['partition'] for s in packed['shards']} != set(QUOTAS)):
        raise ValueError('Published packed dataset differs from the procedural corpus or Control')
    files = {'dataset.json': checksum, 'scores.jsonl': file_digest(directory / 'scores.jsonl')}
    for shard in packed['shards']:
        if not shard['files'] or shard['samples'] < 1:
            raise ValueError('Empty packed shard')
        for name, sha in [*shard['files'].items(), ('row-metadata.jsonl', shard['row_metadata_sha256'])]:
            path = f"{shard['path']}/{name}"
            if path in files or Path(shard['path']).name != shard['path'] or Path(name).name != name:
                raise ValueError(f'Invalid packed path: {path}')
            files[path] = sha
    return packed, files


def verify_archive(path, members):
    remaining = members.copy()
    with gzip.open(path, 'rb') as decompressed:
        with tarfile.open(fileobj=decompressed, mode='r|') as archive:
            for entry in archive:
                if not entry.isfile() or entry.name not in remaining:
                    raise ValueError(f'Unexpected archive member: {entry.name}')
                with archive.extractfile(entry) as stream:
                    if digest(stream) != remaining.pop(entry.name):
                        raise ValueError(f'Archive checksum mismatch: {entry.name}')
        # Read through gzip's CRC and trailer even if tar encountered its end marker first.
        while decompressed.read(CHUNK):
            pass
    if remaining:
        raise ValueError(f'Missing archive member: {next(iter(remaining))}')


def save_archive(root, subtree, files, target, *, extra=None):
    directory = root / subtree
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if not p.is_dir() or p.is_symlink()}
    if actual != set(files):
        raise ValueError(f'File inventory differs from the published {subtree} manifest')
    members = {f'{subtree}/{name}': checksum for name, checksum in files.items()}
    if extra:
        members.update(extra)
    for name, checksum in members.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or file_digest(path) != checksum:
            raise ValueError(f'Source checksum differs: {name}')

    if target.exists():
        verify_archive(target, members)
    else:
        temp = target.with_suffix('.gz.partial')
        with temp.open('wb') as disk:
            with gzip.GzipFile(filename='', mode='wb', fileobj=disk, mtime=0, compresslevel=4) as zipped:
                with tarfile.open(fileobj=zipped, mode='w|') as archive:
                    for name in sorted(members):
                        archive.add(root / name, arcname=name, recursive=False)
            disk.flush()
            os.fsync(disk.fileno())
        verify_archive(temp, members)
        os.replace(temp, target)
    summary = dict(bytes=target.stat().st_size, sha256=file_digest(target), files=len(members))
    print(f"Verified {target} ({summary['bytes']:,} bytes)", flush=True)
    return summary


def publish(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing archive receipt differs: {path}')
        return
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('wb') as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)


def save(root, output, *, wait=False):
    root, output = root.resolve(strict=True), output.resolve()
    if any(output.is_relative_to(root / d) for d in ('data/full', 'packed')):
        raise ValueError('Choose an archive location outside the source corpus and packed arrays')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wait_for(root / 'data/full/manifest.json', wait)
        protocol, _ = read_manifest(root / 'protocol.json')
        manifest, sources, counts = source_files(root, protocol)
        cutoff_sha = manifest['production'].get('cutoff_sha256')
        extra = {'data/cutoff.json': cutoff_sha} if cutoff_sha else None
        archives = {'positions.tar.gz': save_archive(root, 'data/full', sources, output / 'positions.tar.gz', extra=extra)}
        wait_for(root / 'packed/dataset.json', wait)
        packed, arrays = packed_files(root / 'packed', protocol, manifest, sources['manifest.json'])
        archives['packed.tar.gz'] = save_archive(root, 'packed', arrays, output / 'packed.tar.gz')
        receipt = dict(format='procedural-curriculum-archive-v1', experiment='Experiment G', archives=archives,
                       families=manifest['challenge']['families'],
                       positions={k: sum(parts[k] for parts in counts.values()) for k in QUOTAS},
                       seed=protocol['seed'], holdout_card_seed=protocol['holdout_card_seed'],
                       source_manifest_sha256=sources['manifest.json'], dataset_sha256=arrays['dataset.json'],
                       checkpoint_sha256=packed['checkpoint_sha256'], encoder_fingerprint=packed['encoder_fingerprint'],
                       packed_rows={p: sum(s['samples'] for s in packed['shards'] if s['partition'] == p) for p in QUOTAS},
                       runtime=manifest['runtime'])
        if cutoff_sha:
            receipt.update(cutoff_sha256=cutoff_sha, training_by_family=manifest['challenge']['training_by_family'],
                           original_training_target=QUOTAS['training'] * ROUTINES)
        publish(output / 'SHA256SUMS', ''.join(f"{v['sha256']}  {k}\n" for k, v in archives.items()).encode())
        publish(output / 'archive.json', (json.dumps(receipt, sort_keys=True, indent=2) + '\n').encode())
        return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--wait', action='store_true', help='Wait for each stage to publish its complete dataset')
    args = parser.parse_args()
    save(args.run_root, args.output, wait=args.wait)
