"""Publish outcome-learning samples from committed schema-227 decisions.

The raw per-seat sample stream is immutable. Engine revisions name individual
decisions, so all sampled factors for an abandoned action share its disposition.
"""
import hashlib
import json
import os
from pathlib import Path
from bisect import bisect_left, bisect_right
from tempfile import mkdtemp

from ..backends.rustmage import _plain
from .rollout_records import TrajectoryWriter, read_trajectory


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_outcome_file(trajectory):
    path = Path(trajectory['path'])
    if '.audit-' in path.parent.name and path.name in ('raw.pkl.gz','raw.rlt'):
        raise ValueError('The raw audit stream is ineligible for outcome training')
    receipt = trajectory.get('rollback_training')
    if receipt is not None and (receipt.get('format') != 'native-committed-decisions-v1' or
            receipt.get('retained_samples') != trajectory['samples'] or
            receipt.get('training_sha256') != _digest(path)):
        raise ValueError('Committed PPO file disagrees with its pruning receipt')


class RollbackTrajectoryWriter:
    def __init__(self, path, seat):
        self.seat = f'P{seat}'
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stem = path.name.removesuffix('.pkl.gz')
        self.audit_directory = Path(mkdtemp(prefix=stem+'.audit-',dir=path.parent))
        self.raw = TrajectoryWriter(self.audit_directory/'raw.pkl.gz')
        self.path = path if self.raw.numeric is None else path.with_name(stem+'.rlt')
        self.log_path = self.audit_directory/'decisions.jsonl'
        self.log = self.log_path.open('w')
        self.revisions = []
        self.values = []
        self.seen = set()
        self.abandoned = set()
        self.uncertain = set()
        self.boundaries = []
        self.current = None
        self.count = 0
        self.value_sum = self.value_square_sum = 0.
        self.receipt = None
        self.closed = False
        self.flushed_samples = 0

    def before_native_decision(self, raw):
        revision = raw['revision']
        if self.current is not None or revision in self.seen:
            raise ValueError('Missing transition or repeated native decision revision')
        self.current = (revision, raw['actor'], self.raw.count)

    def write(self, sample):
        if self.current is None or self.current[1] != self.seat:
            raise ValueError('PPO sample has no matching learner decision')
        self.raw.write(sample)
        self.revisions.append(self.current[0])
        self.values.append(float(sample.value))

    def prepare_native_transition(self):
        """Flush selected samples before applying or publishing their engine action."""
        if self.current is None:
            raise ValueError('Raw sample flush has no pending native decision')
        if self.raw.count > self.flushed_samples:
            self.raw.flush()
            self.flushed_samples = self.raw.count

    def after_native_transition(self, before, action, after, *, events, requested, forced, policy_decision=None):
        revision, actor, start = self.current
        if (revision, actor) != (before['revision'], before['actor']) or after['revision'] <= revision:
            raise ValueError('Mismatched native PPO transition')
        self.seen.add(revision)
        if action['kind'] == 'ChooseManaRollback':
            # Choosing keep can preserve a real mana production. The recovery
            # control itself is still outside the committed outcome trajectory.
            self.abandoned.add(revision)
        for event in events:
            abandoned = set(event['abandoned_revisions'])
            uncertain = set(event.get('uncertain_revisions', ()))
            retained = set(event.get('retained_revisions', ()))
            if not (abandoned | uncertain | retained) <= self.seen:
                raise ValueError('Rollback referenced an unseen or future decision')
            self.abandoned.update(abandoned)
            self.uncertain.difference_update(retained)
            self.uncertain.update(uncertain)
        if events:
            # State can change even when no sampled choice was withdrawn (e.g.
            # retained mana or a different legal mask). Break temporal adjacency.
            self.boundaries.append(after['revision'])
        row = _plain(dict(revision=revision, next_revision=after['revision'], actor=actor,
                   decision=before['decision'], requested=requested, action=action, forced=bool(forced),
                   raw_sample_range=[start,self.raw.count], events=events))
        # A published range must refer to complete records already visible in
        # the raw stream, even when a timeout kills the worker before close().
        self.prepare_native_transition()
        if policy_decision is not None:
            info = _plain(policy_decision)
            if any(info.get(name) != row[name] for name in ('revision','actor','decision','requested','action')):
                raise ValueError('Original policy menu differs from the committed native decision')
            row['policy_decision'] = info
        self.log.write(json.dumps(_plain(row), separators=(',',':'),allow_nan=False)+'\n')
        self.log.flush()
        self.current = None

    def close(self):
        if not self.closed:
            self.log.close()
            self.raw.close()
            self.closed = True

    def publish(self):
        """Called only for an admitted natural terminal result."""
        if self.receipt is not None or self.current is not None:
            raise ValueError('Repeated or uncommitted terminal rollout')
        self.close()
        excluded = self.abandoned | self.uncertain
        kept_indices = [i for i,r in enumerate(self.revisions) if r not in excluded]
        kept = [self.revisions[i] for i in kept_indices]
        self.count = len(kept)
        # A boundary can lie before the first retained row, inside the sequence,
        # or after its last row. Include raw revisions for all three cases.
        offsets = {bisect_left(kept, rev) for rev in self.boundaries}
        if kept_indices:
            offsets.update(i for i in range(1,len(kept_indices))
                           if kept_indices[i] != kept_indices[i-1]+1)
            if kept_indices[-1] != self.raw.count-1:
                offsets.add(len(kept))
        boundaries = sorted(offsets)
        bootstraps = []
        for offset in boundaries:
            # The next decision in the ORIGINAL behavior stream can bootstrap
            # the decision before a cut when its observation precedes the rewind.
            # Never use a post-rewind value as if it followed that decision.
            value = None
            if offset:
                previous = kept_indices[offset-1]
                following = previous+1
                cut = bisect_right(self.boundaries,self.revisions[previous])
                if (following < self.raw.count and self.revisions[following] in excluded and
                        (cut == len(self.boundaries) or self.revisions[following] < self.boundaries[cut])):
                    value = self.values[following]
            bootstraps.append(value)
        if self.count == self.raw.count:
            # The two paths can share immutable bytes when filtering did no work.
            self.value_sum, self.value_square_sum = self.raw.value_sum, self.raw.value_square_sum
            temp = self.audit_directory/'filtered'
            os.link(self.raw.path,temp)
        else:
            target = TrajectoryWriter(self.audit_directory/'filtered.pkl.gz')
            try:
                for rev, sample in zip(self.revisions, read_trajectory(self.raw.path), strict=True):
                    if rev not in excluded:
                        target.write(sample)
            finally:
                target.close()
            if target.count != self.count:
                raise ValueError('Incomplete filtered PPO trajectory')
            temp = target.path
            self.value_sum, self.value_square_sum = target.value_sum, target.value_square_sum
        temp.replace(self.path)
        self.receipt = dict(format='native-committed-decisions-v1', seat=self.seat,
            raw_path=str(self.raw.path.resolve()), raw_sha256=_digest(self.raw.path),
            decisions_path=str(self.log_path.resolve()), decisions_sha256=_digest(self.log_path),
            training_path=str(self.path.resolve()), training_sha256=_digest(self.path),
            raw_samples=self.raw.count, retained_samples=self.count,
            abandoned_samples=sum(r in self.abandoned for r in self.revisions),
            uncertain_samples=sum(r in self.uncertain and r not in self.abandoned for r in self.revisions),
            # Offsets are between retained samples, zero-based. The audit preserves
            # the uncompressed time ordering including every omitted decision.
            boundary_offsets=boundaries, boundary_revisions=self.boundaries,
            boundary_next_values=bootstraps)
        manifest = self.audit_directory/'pruning.json'
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.receipt,indent=2,allow_nan=False)+'\n')
        temporary.replace(manifest)
        return self.receipt
