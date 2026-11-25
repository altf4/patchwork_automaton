"""Exclude verified adverse choices from game-outcome credit in the original behavior stream."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..neural.rollback_rollouts import verify_outcome_file
from ..neural.rollout_records import TrajectoryWriter, read_trajectory


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _trajectory(trajectory, targets, directory):
    verify_outcome_file(trajectory)
    old = trajectory['rollback_training']
    source = Path(old['raw_path'])
    ledger = Path(old['decisions_path'])
    if _sha(ledger) != old['decisions_sha256'] or _sha(source) != old['raw_sha256']:
        raise ValueError('Causal outcome source differs from native pruning receipt')
    revisions, abandoned, uncertain, boundaries, found = [], set(), set(), [], set()
    for line in ledger.open():
        row = json.loads(line)
        rev = row['revision']
        start, end = row['raw_sample_range']
        if start != len(revisions) or end < start:
            raise ValueError('Noncontiguous raw trajectory sample ranges')
        if rev in targets:
            if row['actor'] != old['seat'] or not all(start <= i < end for i in targets[rev]):
                raise ValueError('Causal outcome exclusion does not match acting seat and sample range')
            found.add(rev)
        revisions.extend([rev] * (end-start))
        if row['action']['kind'] == 'ChooseManaRollback':
            abandoned.add(rev)
        for event in row['events']:
            abandoned.update(event['abandoned_revisions'])
            uncertain.difference_update(event.get('retained_revisions', ()))
            uncertain.update(event.get('uncertain_revisions', ()))
        if row['events']:
            boundaries.append(row['next_revision'])
    if found != set(targets) or len(revisions) != old['raw_samples'] or boundaries != old['boundary_revisions']:
        raise ValueError('Causal outcome exclusion or native boundary missing in original stream')
    excluded = abandoned | uncertain
    if sum(r not in excluded for r in revisions) != old['retained_samples']:
        raise ValueError('Native receipt and reconstructed retained trajectory differ')
    # All policy factors of the verified action lose outcome credit, including any domain factors.
    removed = sum(r in targets and r not in excluded for r in revisions)
    if not removed:
        return trajectory, 0
    excluded.update(targets)
    kept = [i for i,r in enumerate(revisions) if r not in excluded]
    if not kept:
        return None, removed
    cuts = set()
    kept_revisions = [revisions[i] for i in kept]
    cuts.update(bisect_left(kept_revisions, b) for b in boundaries)
    if kept[0] > 0:
        cuts.add(0)
    cuts.update(j for j in range(1,len(kept)) if kept[j-1]+1 != kept[j])
    if kept[-1]+1 < len(revisions):
        cuts.add(len(kept))
    directory.mkdir(parents=True, exist_ok=True)
    name = f"game-{trajectory['game_id']}-p{trajectory['player']}"
    receipt_path = directory / (name + '.json')
    pins = dict(original_training_sha256=old['training_sha256'], raw_sha256=old['raw_sha256'],
                decisions_sha256=old['decisions_sha256'], excluded_revisions=sorted(targets))
    if receipt_path.is_file():
        saved = json.loads(receipt_path.read_text())
        if saved['inputs'] != pins:
            raise ValueError('Refusing to replace a different causal outcome receipt')
        result = dict(trajectory, **saved['fields'])
        verify_outcome_file(result)
        return result, removed
    with TemporaryDirectory(dir=directory) as tmp:
        writer = TrajectoryWriter(Path(tmp)/(name+'.pkl.gz'))
        values = []
        try:
            for revision, sample in zip(revisions, read_trajectory(source), strict=True):
                values.append(float(sample.value))
                if revision not in excluded:
                    writer.write(sample)
        finally:
            writer.close()
        if writer.count != len(kept):
            raise ValueError('Incomplete causal outcome trajectory')
        next_values = []
        for offset in sorted(cuts):
            bootstrap = None
            if offset:
                previous = kept[offset-1]
                following = previous + 1
                b = bisect_right(boundaries, revisions[previous])
                if (following < len(values) and revisions[following] in excluded and
                        (b == len(boundaries) or revisions[following] < boundaries[b])):
                    bootstrap = values[following]
            next_values.append(bootstrap)
        path = directory / writer.path.name
        digest = _sha(writer.path)
        writer.path.replace(path)
        receipt = dict(old, retained_samples=writer.count, training_path=str(path),
                       training_sha256=digest, boundary_offsets=sorted(cuts), boundary_next_values=next_values,
                       causal_exclusions=pins, causal_excluded_samples=removed)
        fields = dict(path=str(path), samples=writer.count, rollback_training=receipt,
                      value_sum=float(writer.value_sum), value_square_sum=float(writer.value_square_sum))
        if 'sha256' in trajectory:
            fields['sha256'] = digest
        pending = Path(tmp)/'receipt.json'
        pending.write_text(json.dumps(dict(inputs=pins, fields=fields), allow_nan=False)+'\n')
        pending.replace(receipt_path)
    result = dict(trajectory, **fields)
    verify_outcome_file(result)
    return result, removed


def prune_causal_outcomes(prepared, exclusions, *, rows, output_directory):
    """Use fresh terminal training outcomes only. Censored games have no terminal targets."""
    by_index = {r['index']:r for r in rows}
    grouped = defaultdict(lambda: defaultdict(set))
    censored, already, removed_total = 0, 0, 0
    for e in exclusions:
        row = by_index[e['game_index']]
        if row['partition'] != 'training' or e['seat'] not in (0,1):
            raise ValueError('Unexpected seat or split in causal exclusion')
        if row.get('adjudicated'):
            censored += 1
            continue
        grouped[row['seed'],e['seat']][e['revision']].add(e['raw_sample_index'])
    kept = []
    for t in prepared:
        targets = grouped.pop((t['game_id'],t['player']), None)
        if targets:
            t, removed = _trajectory(t, targets, Path(output_directory).resolve())
            removed_total += removed
            already += int(removed == 0)
        if t is not None:
            kept.append(t)
    for seed, seat in grouped:
        row = next(r for r in rows if r['seed'] == seed)
        if row['rollback_training_by_seat'][f'P{seat}']['retained_samples'] != 0:
            raise ValueError('Missing committed terminal training trajectory')
        already += 1
    return kept, dict(verified_exclusions=len(exclusions), adjudicated_without_outcome=censored,
                      newly_pruned_samples=removed_total, trajectories_already_pruned=already,
                      input_trajectories=len(prepared), output_trajectories=len(kept))
