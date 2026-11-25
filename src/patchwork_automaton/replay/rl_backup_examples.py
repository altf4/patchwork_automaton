"""One frozen self-play training round's attributable native backup decisions."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .causal_backup_labels import FORMAT as CAUSAL_FORMAT
from .block_cancel_loss import _read_event, join_packed
from .hartford_native_features import NativeEncoder
from .hartford_native_model import TensorStore


class RoundBackupExamples:
    def __init__(self, descriptors, model, budget_bytes):
        """Use only the manifest-selected, checked NPZ bytes. Never scan a directory."""
        self.fingerprint = NativeEncoder(model.native_cards).manifest()['fingerprint']
        self.budget = budget_bytes
        self.sources = []
        parts, chunks, identities, incidents = [], [], set(), set()
        self.versions = set()
        self.learner_hashes = set()
        self.games = set()
        self.families = Counter()
        self.causes = Counter()
        self.input_bytes = 0
        manifest = hashlib.sha256()
        for row in descriptors:
            if row['partition'] != 'training':
                raise ValueError('Backup optimization accepts only the training partition')
            path = Path(row['path'])
            payload = path.read_bytes()
            label_sha = hashlib.sha256(payload).hexdigest()
            if label_sha != row['sha256']:
                raise ValueError(f'Backup label checksum changed: {path}')
            identity, arrays, meta = _read_event(path, self.fingerprint, payload)
            keys = ('seed', 'game_index', 'seat', 'causal_revision', 'committed_revision', 'family')
            if meta['format'] != CAUSAL_FORMAT:
                raise ValueError('PPO backup target requires a verified native alternative')
            if (any(meta[key] != row[key] for key in keys)
                    or meta['evidence']['attempt_id'] != row['attempt_id']
                    or meta['source']['game_manifest_sha256'] != row['game_manifest_sha256']):
                raise ValueError('Backup from another game, seat, decision or engine contract')
            if (meta['source']['behavior_version'] != row['behavior_version']
                    or meta['source']['learner_checkpoint_sha256'] != row['learner_checkpoint_sha256']):
                raise ValueError('Backup from another frozen behavior policy')
            incident = (*identity[:3],('attempt',row['attempt_id']) if row['attempt_id'] is not None
                        else ('declaration',row['committed_revision']))
            if identity in identities or incident in incidents:
                raise ValueError('Duplicate penalty for the same selection or incident')
            identities.add(identity)
            incidents.add(incident)
            receipt = path.with_suffix('.json').read_bytes()
            if hashlib.sha256(receipt).hexdigest() != row['receipt_sha256']:
                raise ValueError(f'Backup engine receipt checksum changed: {path}')
            receipt = json.loads(receipt)
            if receipt != meta or receipt['label_file'] != path.name:
                raise ValueError('Backup engine receipt and packed original choice disagree')
            for key in ('sha256', 'receipt_sha256', 'game_manifest_sha256', 'learner_checkpoint_sha256'):
                encoded = bytes.fromhex(row[key])
                if len(encoded) != 32:
                    raise ValueError(f'Invalid backup receipt digest: {key}')
                manifest.update(encoded)
            self.versions.add(row['behavior_version'])
            self.learner_hashes.add(row['learner_checkpoint_sha256'])
            self.games.add((row['seed'], row['game_index']))
            self.families[meta['family']] += 1
            self.causes[meta['cause']] += 1
            size = sum(a.nbytes for a in arrays.values())
            if size > budget_bytes:
                raise ValueError('One original backup observation exceeds the declared input budget')
            self.sources.append((path, label_sha, size))
            self.input_bytes += size
            if self.input_bytes <= budget_bytes:
                parts.append(arrays)
                if len(parts) == 256:
                    chunks.append(join_packed(parts))
                    parts.clear()
            elif parts or chunks:
                parts.clear()
                chunks.clear()
        if len(self.versions) != 1 or len(self.learner_hashes) != 1:
            raise ValueError('Expected backup examples from one frozen behavior version and checkpoint')
        if parts:
            chunks.append(join_packed(parts))
        self.count = len(identities)
        self.digest = manifest.hexdigest()
        self.store = None
        if chunks:
            with tf.device('/CPU:0'):
                self.store = TensorStore(join_packed(chunks))
        self.epoch = None

    def select(self, epoch, batch_index, batches):
        # Backtracking repeats precisely the same examples as the original proposal.
        # Keep this RNG independent of normal PPO's training sample permutations.
        if self.epoch != epoch:
            rng = np.random.default_rng([int(self.digest[:16], 16), epoch])
            self.order = rng.permutation(self.count).astype(np.int32)
            self.epoch = epoch
        return self.order[batch_index * self.count // batches : (batch_index + 1) * self.count // batches]

    def chunks(self, ids, max_batch):
        start, used = 0, 0
        for i, idx in enumerate(ids):
            size = self.sources[idx][2]
            if i > start and (i-start >= max_batch or used+size > self.budget):
                yield ids[start:i]
                start, used = i, 0
            used += size
        if start < len(ids):
            yield ids[start:]

    def batch(self, ids):
        with tf.device('/CPU:0'):
            if self.store is not None:
                return self.store.batch(tf.convert_to_tensor(ids, tf.int32))
            parts = []
            for idx in ids:
                path, pinned, _ = self.sources[idx]
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != pinned:
                    raise ValueError(f'Backup label changed after admission: {path}')
                parts.append(_read_event(path, self.fingerprint, payload)[1])
            return TensorStore(join_packed(parts)).batch(tf.range(len(ids)))

    def describe(self):
        return dict(unique_events=self.count, games=len(self.games), input_bytes=self.input_bytes,
                    storage='memory' if self.store is not None else 'streamed', input_budget_bytes=self.budget,
                    behavior_version=next(iter(self.versions)), learner_checkpoint_sha256=next(iter(self.learner_hashes)),
                    descriptor_sha256=self.digest,
                    by_family=dict(sorted(self.families.items())), by_cause=dict(sorted(self.causes.items())))
