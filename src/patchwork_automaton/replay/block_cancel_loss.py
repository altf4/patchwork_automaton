"""Negative supervision from native backup receipts and their sampled policy menus."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .cache_hartford_native import digest
from .block_failure_records import FORMAT
from . import backup_failure_records as backup
from . import causal_backup_labels as causal
from .hartford_native_features import VERSION


def _read_event(path, fingerprint, payload=None):
    with np.load(path if payload is None else io.BytesIO(payload), allow_pickle=False) as event:
        meta = json.loads(event['event_metadata'].item())
        arrays = {key: event[key] for key in event.files if key != 'event_metadata'}
    options = meta['options']
    index = meta['chosen_index']
    if (meta['feature_version'] != VERSION or meta['encoder_fingerprint'] != fingerprint or len(options) < 2
            or type(index) is not int or not 0 <= index < len(options)
            or options[index] != meta['action']
            or list(arrays['action']) != [index] or list(arrays['action_splits']) != [0, len(options)]
            or len(arrays['roles']) != len(options)):
        raise ValueError(f'Invalid backup training example: {path}')
    if meta['format'] == FORMAT:
        if (meta['cause'] != 'forced_dead_end' or meta['cancel_revision'] <= meta['revision']
                or meta['finish_was_legal'] is not True or {'kind': 'FinishBlockers'} not in options
                or meta['action']['kind'] != 'Block'):
            raise ValueError(f'Invalid legacy block-cancel evidence: {path}')
        before = sorted(tuple(pair) for pair in meta['declaration_before'])
        after = sorted(tuple(pair) for pair in meta['declaration_after'])
        edge = meta['action']['blocker'], meta['action']['attacker']
        if edge in before or sorted([*before, edge]) != after:
            raise ValueError(f'Block-cancel choice differs from resulting declaration: {path}')
        meta.update(family='block', attribution='declaration_choice')
    elif meta['format'] == backup.FORMAT:
        backup.validate_attribution(meta)
    elif meta['format'] == causal.LEGACY_FORMAT:
        causal.validate_legacy_counterfactual(meta)
    elif meta['format'] == causal.FORMAT:
        causal.validate_counterfactual(meta)
        from .alias_backup_proof import validate_aliases
        aliases = causal.actor_aliases(arrays,index)
        if options.index(meta['proof']['alternative_action']) in aliases:
            raise ValueError('Actor cannot distinguish the selected action from the verified alternative')
        validate_aliases(meta['proof'], options, aliases, meta['alias_certificates'])
    else:
        raise ValueError(f'Unrecognized backup format: {path}')
    identity = tuple(meta[key] for key in ('seed', 'game_index', 'seat', 'revision'))
    if meta['format'] in (backup.FORMAT, causal.LEGACY_FORMAT):
        identity = (*identity[:3], meta['committed_revision'], meta['family'], meta['evidence'].get('attempt_id'))
    return identity, arrays, meta


def read_event(path, fingerprint):
    identity, arrays, _ = _read_event(path, fingerprint)
    return identity, arrays


def join_packed(parts):
    """Join Hartford stores without changing local graph indices or interning new feature rows."""
    if not parts:
        raise ValueError('No packed backup stores')
    if len(parts) == 1:
        return parts[0]
    keys = parts[0].keys()
    if any(part.keys() != keys for part in parts):
        raise ValueError('Packed backup stores have different columns')
    offsets = {}
    merged = {}
    for key in keys:
        if not key.endswith('_splits'):
            continue
        last = np.array([part[key][-1] for part in parts], np.int64)
        ends = np.cumsum(last)
        if ends[-1] > np.iinfo(np.int32).max:
            raise OverflowError(f'Packed backup store exceeds the Hartford index limit for {key}')
        starts = np.r_[0, ends[:-1]].astype(np.int32)
        offsets[key] = starts
        merged[key] = np.concatenate([np.zeros(1, np.int32),
                    *(part[key][1:] + start for part, start in zip(parts, starts, strict=True))])
    # Sparse feature row ids address the interned rows (not the nonzero entries).
    shifted = {}
    for feature in ('nodes', 'local', 'context'):
        counts = [len(part[feature + '_splits']) - 1 for part in parts]
        shifted[feature + '_row_ids'] = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int32)
    shifted.update(identity_base_nodes=offsets['node_splits'],
                   identity_roles=offsets['identity_splits'], identity_context=offsets['identity_splits'])
    for key in keys - merged.keys():
        if key in shifted:
            merged[key] = np.concatenate([part[key] + start for part, start in zip(parts, shifted[key], strict=True)])
        else:
            merged[key] = np.concatenate([part[key] for part in parts])
    return merged


class BackupExamples:
    def __init__(self, root, fingerprint, *, cache_packed=False):
        self.files = sorted(Path(root).rglob('*.npz'))
        if not self.files:
            manifest_path = Path(root) / 'manifest.json'
            if not manifest_path.is_file():
                raise ValueError(f'No confirmed backup examples found in {root}')
            contents = json.loads(manifest_path.read_bytes())
            summary = contents['summary']
            if (summary['format'] != causal.ROUND_FORMAT or summary['fingerprint'] != fingerprint
                    or summary['training_labels'] != 0 or summary['label_descriptors_sha256'] != causal._digest([])
                    or any(g['labels'] for g in contents['games'])):
                raise ValueError(f'Missing confirmed backup examples in {root}')
        self.fingerprint = fingerprint
        self.hashes = {}
        self.tags = {}
        manifest = hashlib.sha256()
        identities = set()
        incidents = set()
        parts, chunks = [], []
        for path in self.files:
            payload = path.read_bytes()
            identity, arrays, meta = _read_event(path, fingerprint, payload)
            if meta['format'] != causal.FORMAT:
                raise ValueError('Imitation backup target requires a verified native alternative')
            attempt = meta['evidence']['attempt_id']
            incident = (*identity[:3],('attempt',attempt) if attempt is not None else
                        ('declaration',meta['committed_revision']))
            if identity in identities or incident in incidents:
                raise ValueError(f'Duplicate penalty for the same selection or incident: {path}')
            if json.loads(path.with_suffix('.json').read_bytes()) != meta or meta['label_file'] != path.name:
                raise ValueError('Certified backup receipt and packed observation disagree')
            identities.add(identity)
            incidents.add(incident)
            self.hashes[path] = hashlib.sha256(payload).hexdigest()
            self.tags[path] = (meta['family'], meta['attribution'], meta['cause'], meta['format'])
            manifest.update(bytes.fromhex(self.hashes[path]))
            if cache_packed:
                parts.append(arrays)
                if len(parts) == 256:
                    chunks.append(join_packed(parts))
                    parts.clear()
        self.digest = manifest.hexdigest()
        if parts:
            chunks.append(join_packed(parts))
        self.packed = join_packed(chunks) if chunks else None

    def coverage(self, files):
        tags = [self.tags[path] for path in files]
        return {name: dict(sorted(Counter(tag[i] for tag in tags).items()))
                for i, name in enumerate(('by_family', 'by_attribution', 'by_cause', 'by_format'))}

    def arrays(self, path):
        if digest(path) != self.hashes[path]:
            raise ValueError(f'Block-cancel example changed during training: {path}')
        return read_event(path, self.fingerprint)[1]

    def schedule(self, batches, seed, epoch):
        """Mix at most one distinct example per positive batch in an epoch."""
        rng = np.random.default_rng([seed, epoch])
        count = min(len(self.files), batches)
        positions = rng.choice(batches, count, replace=False)
        files = rng.choice(len(self.files), count, replace=False)
        return {int(step): self.files[i] for step, i in zip(positions, files, strict=True)}

    def grouped_schedule(self, batches, seed, epoch):
        """A seed-stable partition across the original positive updates; no repeated or dropped labels."""
        if batches < 1:
            raise ValueError('At least one positive update is required')
        n = len(self.files)
        if not n:
            return {}
        rng = np.random.default_rng([seed, epoch])
        positions = rng.choice(batches, min(batches, n), replace=False)
        ids = rng.choice(n, n, replace=False).astype(np.int32)
        return dict(zip(map(int, positions), np.array_split(ids, len(positions)), strict=True))

    def epoch_receipt(self, schedule, steps, used):
        ordered = [schedule[i] for i in range(steps) if i in schedule]
        ids = np.concatenate(ordered) if ordered else np.empty(0, np.int32)
        if (used != len(self.files) or len(ids) != used or len(ordered) != len(schedule)
                or not np.array_equal(np.sort(ids), np.arange(used))):
            raise ValueError('Incomplete or duplicate negative supervision in a completed epoch')
        sizes = np.array([len(schedule[i]) if i in schedule else 0 for i in range(steps)], dtype='<i4')
        ordering = hashlib.sha256(sizes.tobytes() + ids.astype('<i4', copy=False).tobytes()).hexdigest()
        return dict(examples=used, corpus_sha256=self.digest, schedule_sha256=ordering,
                    positive_batches=steps, mixed_batches=len(ordered),
                    batch_size_histogram=dict(sorted(Counter(map(int, sizes)).items())),
                    **self.coverage(self.files))


# The prior experiment imports this name when collecting its v1-only corpus.
BlockCancelExamples = BackupExamples


def rejected_choice_loss(logits, index):
    """One pre-rollback decision. Softplus stays finite for confident mistakes."""
    import tensorflow as tf
    tf.debugging.assert_greater(tf.size(logits), 1)
    alternatives = tf.boolean_mask(logits, tf.range(tf.size(logits)) != index)
    return tf.nn.softplus(tf.gather(logits, index) - tf.reduce_logsumexp(alternatives))


def grouped_rejected_choice_loss(logits, owner, labels):
    """Mean -log(1-p_bad) over ragged menus. Exclude each bad logit before centering."""
    import tensorflow as tf
    n = tf.size(labels)
    tf.debugging.assert_equal(tf.gather(owner, labels), tf.range(n))
    alternate = tf.range(tf.size(logits)) != tf.gather(labels, owner)
    alternate_logits = tf.boolean_mask(logits, alternate)
    alternate_owner = tf.boolean_mask(owner, alternate)
    peak = tf.math.unsorted_segment_max(alternate_logits, alternate_owner, n)
    centered = alternate_logits - tf.gather(peak, alternate_owner)
    mass = tf.math.unsorted_segment_sum(tf.exp(centered), alternate_owner, n)
    tf.debugging.assert_positive(mass)
    return tf.reduce_mean(tf.nn.softplus((tf.gather(logits, labels) - peak) - tf.math.log(mass)))
