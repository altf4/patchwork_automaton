"""Validate the published snapshot of a procedural curriculum stopped between batches."""
import hashlib
import json
from pathlib import Path


def sealed_training_counts(manifest, cutoff_path):
    """Bind a full corpus to the explicit boundary recorded by its generator."""
    challenge = manifest['challenge']
    production = manifest['production']
    quotas = challenge['quotas']
    families = challenge['families']
    seal = Path(cutoff_path).read_bytes()
    receipt = json.loads(seal)
    seal_hash = hashlib.sha256(seal).hexdigest()
    counts = challenge.get('training_by_family', {})
    if (receipt.get('format') != 'tactical-curriculum-cutoff-v1' or production['stage'] != 'full'
            or challenge['purpose'] != 'coverage'
            or production.get('cutoff_sha256') != seal_hash
            or receipt['protocol_sha256'] != production['protocol_sha256']
            or not isinstance(counts, dict) or set(counts) != set(families) or counts != receipt['training_by_family']
            or any(type(n) is not int or not 0 < n <= quotas['training'] for n in counts.values())
            or any(quotas[p] != receipt[p + '_per_family'] for p in ('validation', 'test'))):
        raise ValueError('Cutoff receipt, corpus identity or family quotas differ')
    total = sum(counts.values()) + len(families) * (quotas['validation'] + quotas['test'])
    if (manifest['records'] != total or manifest['independent_parents'] != total
            or type(receipt['highest_record_id']) is not int or receipt['highest_record_id'] < total):
        raise ValueError('Frozen independent-parent count differs from the generation cutoff')
    return counts, seal_hash


def cutoff_training_counts(manifest_path, families, target, *, source_sha256):
    """Admit the pinned source, cutoff receipt and coverage before scheduling training."""
    path = Path(manifest_path)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != source_sha256:
        raise ValueError('Cutoff manifest differs from the registered source')
    manifest = json.loads(payload)
    counts, seal_hash = sealed_training_counts(manifest, path.parent.parent / 'cutoff.json')
    quotas = manifest['challenge']['quotas']
    coverage = (path.parent / 'coverage.json').read_bytes()
    expected = {f'{family}/{part}': counts[family] if part == 'training' else quotas[part]
                for family in counts for part in ('training', 'validation', 'test')}
    if (set(counts) != set(families) or len(manifest['challenge']['families']) != len(families)
            or quotas['training'] != target or manifest['coverage_sha256'] != hashlib.sha256(coverage).hexdigest()
            or json.loads(coverage)['independent_parents_by_family_partition'] != expected):
        raise ValueError('Cutoff coverage differs from the sealed position counts')
    return counts, seal_hash
