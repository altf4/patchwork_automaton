"""Game-scoped, immutable receipts for schema-227 on-policy backup supervision."""
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

from .backup_failure_records import FORMAT, BackupFailureRecorder
from .runtime_227 import RUNTIME_SCHEMA
from ..rl.hartford_evaluation import atomic_json, sha256

GAME_FORMAT = 'hartford-selfplay-backups-v1'


def _read(path):
    return json.loads(Path(path).read_bytes())


def _pin(path, data):
    if path.exists():
        if _read(path) != data:
            raise ValueError(f'Different backup receipt at {path}')
    else:
        atomic_json(path, data)


def training_seats(game, version, *, output, record_ppo):
    """Only an explicitly scheduled training game can publish auxiliary labels."""
    if game.get('outcome_only') is True:
        if game.get('backup_seats'):
            raise ValueError('Outcome-only self-play cannot schedule backup supervision')
        return []
    if output is None or not record_ppo or game.get('partition') != 'training':
        if game.get('backup_seats'):
            raise ValueError('Backup supervision is restricted to on-policy training games')
        return []
    if 'backup_seats' not in game:
        return []
    seats = game['backup_seats']
    seat = game['learner_seat']
    if not seats:  # Critic-only warmup deliberately has no actor supervision.
        return []
    if (type(seats) is not list or seats != sorted(set(seats))
            or any(type(s) is not int or s not in (0, 1) for s in seats)
            or seat not in seats or game.get('behavior_version', version) != version
            or not isinstance(game.get('learner_checkpoint_sha256'),str)
            or len(game['learner_checkpoint_sha256']) != 64):
        raise ValueError('Invalid on-policy recording seats or behavior policy')
    current = (game.get('opponent_kind') == 'frozen_neural' and game.get('opponent_version') == version
               and game.get('opponent_checkpoint_sha256') == game['learner_checkpoint_sha256'])
    if seats != ([0,1] if current else [seat]):
        raise ValueError('Recording seat must use the current behavior policy')
    return seats


def new_game_directory(game, output):
    root = Path(output).resolve().parent / 'backup-events'
    root.mkdir(parents=True, exist_ok=True)
    # A crashed game with no completed handoff can be replayed without importing
    # orphan rows from the earlier attempt (including a different timeout prefix).
    return Path(mkdtemp(prefix=f"game-{game['index']}-seed-{game['seed']}-", dir=root))


def _event_paths(root, game, seat):
    directory = BackupFailureRecorder(root, game, seat).directory
    return directory, sorted(directory.glob('backup-*.json'))


def _restore_orphan_labels(directory, paths, interrupted, fingerprint):
    receipts = {p.stem for p in paths}
    for label in sorted(directory.glob('backup-*.npz')):
        if label.stem in receipts:
            continue
        if not interrupted:
            raise ValueError(f'Native backup label has no committed receipt: {label}')
        # Publishing a confirmed event is NPZ first, JSON second. A kill between
        # the writes leaves a complete atomic NPZ with the original receipt inside.
        from .block_cancel_loss import _read_event
        _, _, meta = _read_event(label, fingerprint)
        if meta['format'] != FORMAT or meta['label_file'] != label.name:
            raise ValueError('Unexpected interrupted backup event')
        keys = ('format','seed','game_index','seat','before_revision','committed_revision','family','cause',
                'forced','recovery_action','attribution','evidence','label_file','causal_revision')
        _pin(label.with_suffix('.json'), {key:meta[key] for key in keys})


def _counts(entries):
    from .backup_events import counters
    stats = counters()
    for entry in entries:
        attributed = bool(entry['label_file'])
        stats['events'] += 1
        stats['attributed'] += int(attributed)
        for key,value in [('by_family',entry['family']),('by_cause',entry['cause'])]:
            counts = stats[key]
            counts[value] = counts.get(value,0) + 1
        if attributed:
            counts = stats['attributed_by_family']
            counts[entry['family']] = counts.get(entry['family'],0) + 1
    return stats


def seal_game(root, game, row, version, fingerprint):
    root = Path(root)
    if row['status'] not in ('win','loss','draw','cutoff'):
        return
    game_events = []
    stats = {}
    for seat in game['backup_seats']:
        directory, paths = _event_paths(root, game, seat)
        interrupted = row.get('reason') == 'wall_clock_timeout'
        _restore_orphan_labels(directory, paths, interrupted, fingerprint)
        entries = []
        for path in sorted(directory.glob('backup-*.json')):
            event = _read(path)
            if ((event['format'], event['seed'], event['game_index'], event['seat']) !=
                    (FORMAT, game['seed'], game['index'], seat)):
                raise ValueError('Backup event belongs to a different scheduled seat')
            label = event['label_file']
            if label is not None and (label != path.with_suffix('.npz').name or (directory/label).is_symlink()):
                raise ValueError('Unexpected backup label reference')
            entry = {key:event[key] for key in ('seat','family','cause','label_file','causal_revision','committed_revision')}
            entry.update(receipt=str(path.relative_to(root)), receipt_sha256=sha256(path),
                         label_sha256=sha256(directory/label) if label else None)
            entries.append(entry)
        stats[f'P{seat}'] = _counts(entries)
        if not interrupted and (row.get('backups_by_seat') or {}).get(f'P{seat}') != stats[f'P{seat}']:
            raise ValueError('Native backup counters differ from committed receipts')
        game_events.extend(entries)
    row['backups_by_seat'] = stats
    row['backups'] = stats[f"P{game['learner_seat']}"]
    manifest = dict(format=GAME_FORMAT, schema=RUNTIME_SCHEMA, partition='training',
                    seed=game['seed'], game_index=game['index'], behavior_version=version,
                    learner_checkpoint_sha256=game['learner_checkpoint_sha256'], fingerprint=fingerprint,
                    seats=game['backup_seats'], events=game_events, by_seat=stats)
    path = root / 'game.json'
    _pin(path, manifest)
    row['backup_auxiliary'] = dict(path=str(path.resolve()), sha256=sha256(path),
                                   events=len(game_events), labels=sum(bool(e['label_file']) for e in game_events))


def verified_round_backups(rows, schedule, version, fingerprint, *, directory):
    """Re-admit only labels linked from the current round's exact completed game handoffs."""
    from .block_cancel_loss import _read_event
    expected = {g['index']:g for g in schedule}
    actual = {r['index']:r for r in rows}
    if len(expected)!=len(schedule) or len(actual)!=len(rows) or set(actual)!=set(expected):
        raise ValueError('Missing or duplicate game in self-play backup corpus')
    allowed = Path(directory).resolve()/'backup-events'
    result = []
    unique = set()
    for index, game in sorted(expected.items()):
        row = actual[index]
        if row['seed']!=game['seed'] or row.get('partition')!=game['partition'] or row['behavior_version']!=version:
            raise ValueError('Backup game/partition differs from frozen schedule')
        handoff = _read(Path(directory) / 'handoffs' / f'game-{index}.json')
        payload = json.dumps(handoff['row'], sort_keys=True, separators=(',',':'), allow_nan=False).encode()
        if (hashlib.sha256(payload).hexdigest() != handoff['sha256'] or
                any(handoff['row'].get(k) != v for k,v in game.items()) or
                handoff['row']['behavior_version'] != version or
                handoff['row'].get('backup_auxiliary') != row.get('backup_auxiliary')):
            raise ValueError('Game backup receipt differs from completed worker handoff')
        seats = training_seats(game,version,output=directory,record_ppo=True)
        pointer = row.get('backup_auxiliary')
        if not seats:
            if pointer is not None:
                raise ValueError('Unscheduled held-out or frozen backup supervision')
            continue
        if pointer is None:
            raise ValueError('Missing per-game backup receipt, including zero-event games')
        path = Path(pointer['path']).resolve()
        if not path.is_relative_to(allowed) or path.name!='game.json' or sha256(path)!=pointer['sha256']:
            raise ValueError('Game backup manifest path or digest differs')
        m = _read(path)
        if ((m['format'],m['schema'],m['seed'],m['game_index'],m['behavior_version'],m['fingerprint'],m['partition'],
             m['learner_checkpoint_sha256'],m['seats'],m['by_seat']) !=
            (GAME_FORMAT,RUNTIME_SCHEMA,game['seed'],index,version,fingerprint,'training',
             game['learner_checkpoint_sha256'],seats,row['backups_by_seat'])):
            raise ValueError('Game backup manifest differs from current behavior or rollout')
        actual_counts = {}
        actual_receipts = set()
        for seat in seats:
            folder, paths = _event_paths(path.parent,game,seat)
            actual_receipts.update(p.relative_to(path.parent).as_posix() for p in paths)
            actual_counts[f'P{seat}'] = _counts([e for e in m['events'] if e['seat']==seat])
        if (actual_counts!=m['by_seat'] or len(actual_receipts)!=len(m['events'])
                or actual_receipts!={e['receipt'] for e in m['events']}
                or len(m['events'])!=pointer['events']
                or sum(bool(e['label_file']) for e in m['events'])!=pointer['labels']):
            raise ValueError('Game backup manifest inventory differs')
        for entry in m['events']:
            receipt = (path.parent/entry['receipt']).resolve()
            if not receipt.is_relative_to(path.parent) or sha256(receipt)!=entry['receipt_sha256']:
                raise ValueError('Native backup receipt checksum differs')
            event = _read(receipt)
            if any(event[k]!=entry[k] for k in ('seat','family','cause','label_file','causal_revision','committed_revision')):
                raise ValueError('Event and game manifest differ')
            if not entry['label_file']:
                continue
            label = receipt.with_suffix('.npz')
            if entry['label_file']!=label.name or label.resolve().parent!=receipt.parent or sha256(label)!=entry['label_sha256']:
                raise ValueError('Native backup label checksum differs')
            identity, _, meta = _read_event(label,fingerprint)
            if (meta['format']!=FORMAT or meta['seed']!=game['seed'] or meta['game_index']!=index
                    or any(meta[k]!=v for k,v in event.items()) or meta['seat'] not in seats):
                raise ValueError('Packed backup does not match the accepted native event')
            if identity in unique:
                raise ValueError('Duplicate committed native backup event')
            unique.add(identity)
            result.append(dict(path=str(label),sha256=entry['label_sha256'],seed=game['seed'],game_index=index,
                seat=meta['seat'],causal_revision=meta['causal_revision'],committed_revision=meta['committed_revision'],
                family=meta['family'],attempt_id=meta['evidence']['attempt_id'],behavior_version=version,partition='training',
                learner_checkpoint_sha256=game['learner_checkpoint_sha256'],receipt_sha256=entry['receipt_sha256'],
                game_manifest_sha256=pointer['sha256']))
    return result
