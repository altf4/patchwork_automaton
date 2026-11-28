"""Join recorded game-one registrations and seat-specific history to Arena decisions."""
from bisect import bisect_right
from collections import Counter
import gzip
import json
from pathlib import Path

from .decklist_features import ARM_STATUS, SCHEMA


def load_evidence(path):
    if path is None:
        return {}
    opener = gzip.open if Path(path).suffix == '.gz' else open
    evidence = {}
    with opener(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['capture_sha256'], row['match_id'], row['game_number'])
            if row.get('version') != SCHEMA or key in evidence:
                raise ValueError('Unknown or duplicate game in decklist evidence')
            evidence[key] = row
    return evidence


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _cursor(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(n) is not int or n < 0 for n in value)):
        raise ValueError('Missing source block and message position')
    return tuple(value)


class GameEvidence:
    """A trusted sidecar ties each seat's complete event ledger to its source capture.

    Every event lists simultaneously identifiable starting copies, once per card
    in that view. Physical IDs cannot link observations across hidden zones.
    """

    def __init__(self, evidence, rows, canonical):
        self.lists = {}
        self.history = {}
        for seat in ('1', '2'):
            entry = evidence['registrations'][seat]
            if not _sha(entry['source_sha256']) or not entry['record']:
                raise ValueError('Missing game-one mainboard provenance')
            pairs = Counter()
            for name, copies in entry['mainboard']:
                if type(copies) is not int or copies <= 0:
                    raise ValueError('Invalid mainboard quantity')
                pairs[canonical(name)] += copies
            if not pairs:
                raise ValueError('Empty game-one registration')
            self.lists[seat] = pairs
        for seat in ('1', '2'):
            other = '2' if seat == '1' else '1'
            history = evidence['histories'][seat]
            if not _sha(history['source_sha256']) or history['from_opening'] is not True:
                raise ValueError('Missing seat history provenance')
            through = history['through_state_id']
            if type(through) is not int or through < 0:
                raise ValueError('Invalid history coverage')
            ids, cursors, bounds, prior = [], [], [], Counter()
            previous, previous_cursor = -1, (-1, -1)
            for event in history['events']:
                state = event['game_state_id']
                if type(state) is not int or not 0 <= state <= through or state < previous:
                    raise ValueError('Unordered or uncovered visibility event')
                cursor = _cursor(event['source_cursor'])
                if cursor < previous_cursor:
                    raise ValueError('Noncausal source message order')
                previous, previous_cursor = state, cursor
                visible = Counter()
                seen = set()
                for card in event['objects']:
                    if (int(seat) not in card['viewers'] or card['owner'] != int(other)
                            or card['origin'] != 'starting_mainboard'):
                        continue
                    ref = card['visible_ref']
                    if type(ref) not in (int, str) or ref in ('', None) or ref in seen:
                        raise ValueError('Duplicate object in a single observation')
                    seen.add(ref)
                    visible[canonical(card['identity'])] += 1
                if visible - self.lists[other]:
                    raise ValueError('Visible evidence exceeds recorded registration')
                current = prior | visible
                if current != prior:
                    ids.append(state)
                    cursors.append(cursor)
                    bounds.append(sorted(current.items()))
                    prior = current
            self.history[seat] = ids, cursors, bounds, through
        for row in rows:
            if row.get('administrative'):
                continue
            seat, state, quality = str(row['seat']), row['game_state_id'], row['quality']
            if (seat not in self.history or type(state) is not int or not 0 <= state <= min(h[3] for h in self.history.values())
                    or not quality['state_id_matches'] or not quality['state_complete']
                    or row.get('server_rewound')):
                raise ValueError('Missing or ambiguous pre-decision history')
            if evidence['histories'][seat]['source_sha256'] != evidence['capture_sha256']:
                raise ValueError('Acting-seat message cursor belongs to another source')
            block, _ = _cursor(row.get('decision_cursor'))
            if type(row.get('block_index')) is not int or block >= row['block_index']:
                raise ValueError('Decision cursor does not precede response')

    def view(self, row, mode):
        seat = str(row['seat'])
        other = '2' if seat == '1' else '1'
        ids, cursors, history, _ = self.history[seat]
        # Enforce both boundaries: a later GRE message can share the state ID.
        i = min(bisect_right(ids, row['game_state_id']), bisect_right(cursors, _cursor(row['decision_cursor']))) - 1
        own, opp = ARM_STATUS[mode]
        cards = sorted(self.lists[other].items()) if opp == 'complete' else []
        if opp == 'partial' and i >= 0:
            cards = history[i]
        return dict(version=SCHEMA, mode=mode,
                    own=dict(status=own, cards=sorted(self.lists[seat].items()) if own == 'complete' else []),
                    opponent=dict(status=opp, cards=cards))


def outside_gameplay(doc):
    excluded = set()
    for row in doc['responses']:
        info = doc['observations'][row['observation']].get('gameInfo', {})
        if (row['response_type'] in ('ClientMessageType_EnterSideboardingReq', 'ClientMessageType_SubmitDeckResp')
                or info.get('stage') == 'GameStage_GameOver' or info.get('matchState') == 'MatchState_GameComplete'):
            excluded.add(row['index'])
    return excluded


def eligible_games(evidence, source, rows, encoder):
    by_game = {}
    for row in rows:
        by_game.setdefault((row['match_id'], row['game_number']), []).append(row)

    def canonical(name):
        card_id = encoder.deck_identity_id(name)
        if not card_id:
            raise ValueError('Registration outside encoder catalogue')
        return encoder.cards[card_id - 1]

    admitted, counts = {}, Counter()
    for key, game_rows in by_game.items():
        item = evidence.get((source['sha256'], *key))
        if key[1] != 1:
            reason = 'not_game_one'
        elif item is None:
            reason = 'missing_registration_or_histories'
        else:
            try:
                admitted[key] = GameEvidence(item, game_rows, canonical)
            except (ValueError, KeyError, TypeError, IndexError):
                reason = 'invalid_registration_or_histories'
            else:
                counts['decklist_games_eligible'] += 1
                continue
        counts['decklist_games_excluded:' + reason] += 1
    return admitted, counts


def decision_view(doc, row, games, mode):
    anchor = row
    if row.get('_staged_anchor'):
        anchor = doc['responses'][row['_staged_transaction']['owner']]
        if (anchor['index'] > row['index'] or any(anchor[k] != row[k] for k in
                ('match_id', 'game_number', 'seat'))):
            raise ValueError('Invalid staged evidence anchor')
    return games[row['match_id'], row['game_number']].view(anchor, mode)


RECEIPT = 'decklist-readiness.json'


def audit_cache(path, source_root, evidence_path, context_path):
    """Check emitted deck inputs, partitions and sample coverage against causal source records."""
    import hashlib
    import numpy as np
    from .cache_hartford_native import digest, atomic_json
    from .decklist_features import seat_arrays
    from .hartford_native_features import NativeEncoder
    from .train_hartford_native import arrays_at

    dataset = json.loads(path.read_text())
    mode = dataset['visibility_mode']
    encoder = NativeEncoder(dataset['encoder']['cards'], visibility_mode=mode)
    if encoder.manifest()['fingerprint'] != dataset['encoder']['fingerprint']:
        raise ValueError('Decklist encoder differs from the packed fingerprint')
    for name, field in (('dataset.json', 'source_dataset_sha256'),
                        ('arena-native-replays.jsonl.gz', 'source_archive_sha256'),
                        ('captures.jsonl.gz', 'source_capture_ledger_sha256'),
                        ('arena-card-map.json.gz', 'source_card_map_sha256'),
                        ('capture_partitions.npy', 'split_sha256')):
        if digest(source_root / name) != dataset[field]:
            raise ValueError(f'Changed source {name}')
    for source, field in ((context_path, 'context_sha256'), (evidence_path, 'decklist_evidence_sha256')):
        if (digest(source) if source else None) != dataset[field]:
            raise ValueError(f'Changed source for {field}')
    evidence = load_evidence(evidence_path)
    partitions = np.load(source_root / 'capture_partitions.npy', allow_pickle=False)
    with gzip.open(source_root / 'captures.jsonl.gz', 'rt') as f:
        sources = [json.loads(line) for line in f][:dataset['captures']]
    if len(sources) != dataset['captures'] or not np.isin(partitions, [0,1]).all():
        raise ValueError('Invalid capture ledger or split')
    counts = Counter()
    cohort = hashlib.sha256()
    n = dataset['chunk_captures']
    by_chunk = {}
    for shard in dataset['shards']:
        directory = (path.parent / shard['path']).resolve()
        if not directory.is_relative_to(path.parent.resolve()):
            raise ValueError('Shard outside dataset')
        by_chunk.setdefault(directory.parent, []).append((directory, shard))
    with (source_root / 'arena-native-replays.jsonl.gz').open('rb') as archive:
        for offset in range(0, len(sources), n):
            chunk = (path.parent / 'chunks' / f'{offset // n:05d}').resolve()
            expected = {}
            with gzip.open(chunk / 'coverage.jsonl.gz','rt') as ledger:
                for source in sources[offset:offset+n]:
                    capture = source['index']
                    archive.seek(source['archive_offset'])
                    doc = json.loads(gzip.decompress(archive.read(source['archive_bytes'])))
                    outside = outside_gameplay(doc)
                    gameplay = [r for r in doc['responses'] if r['index'] not in outside]
                    games, coverage = eligible_games(evidence, source, gameplay, encoder)
                    counts.update(coverage)
                    for key in sorted(games):
                        cohort.update(json.dumps([source['sha256'], *key]).encode() + b'\n')
                    part = ('training', 'validation')[int(partitions[capture])]
                    for row in doc['responses']:
                        rec = json.loads(next(ledger))
                        key = capture, row['index']
                        excluded = ('outside_gameplay' if row['index'] in outside else
                                    'excluded_game' if (row['match_id'], row['game_number']) not in games else None)
                        if ((rec['capture'], rec['response']) != key
                                or (rec['status'] if rec['status'] in ('outside_gameplay','excluded_game') else None) != excluded
                                or (excluded and rec['informative'])
                                or not 0 <= rec['informative'] <= rec['atomic']):
                            raise ValueError('Incorrect coverage for imported game')
                        if rec['informative']:
                            view = decision_view(doc, row, games, mode)
                            arrays = seat_arrays({'decklist_visibility':view}, mode, encoder.deck_identity_id)
                            expected[key] = (arrays, part, rec['informative'])
                if next(ledger, None) is not None:
                    raise ValueError('Unexpected response coverage')
            actual = Counter()
            for directory, shard in by_chunk.pop(chunk, []):
                for name, info in shard['files'].items():
                    if Path(name).name != name or digest(directory / name) != info['sha256']:
                        raise ValueError('Decklist cache shard checksum differs')
                data = arrays_at(directory)
                rows = shard['samples']
                if (data['deck_splits'].shape != (rows*2+1,) or data['deck_status'].shape != (rows,2)
                        or data['deck_splits'][0] != 0 or data['deck_splits'][-1] != len(data['deck_card_ids'])
                        or len(data['deck_copy_counts']) != len(data['deck_card_ids'])
                        or not np.array_equal(data['deck_schema_version'], [SCHEMA])):
                    raise ValueError('Inconsistent decklist shard dimensions')
                for i, key in enumerate(zip(data['capture'], data['response'], strict=True)):
                    features, part, size = expected[key]
                    if (part != shard['partition'] or not np.isclose(data['sample_weight'][i], 1 / size)
                            or not np.array_equal(data['deck_status'][i], features['deck_status'])):
                        raise ValueError('Incorrect packed partition, weight or disclosure')
                    splits = data['deck_splits'][2*i:2*i+3]
                    if not np.array_equal(splits - splits[0], features['deck_splits']):
                        raise ValueError('Incorrect per-seat deck lengths')
                    for field in ('deck_card_ids', 'deck_copy_counts'):
                        if not np.array_equal(data[field][splits[0]:splits[-1]], features[field]):
                            raise ValueError('Packed cards differ from pre-decision evidence')
                    actual[key] += 1
            if actual != Counter({key: value[2] for key, value in expected.items()}):
                raise ValueError('Packed examples differ from imported decision coverage')
    if by_chunk or any(dataset['counts'].get(k, 0) != v for k,v in counts.items()):
        raise ValueError('Imported game coverage differs from the dataset')
    receipt = dict(protocol='hartford-game-one-import-v1', dataset_sha256=digest(path),
                   common_cohort_sha256=cohort.hexdigest(), coverage=dict(counts),
                   encoder_fingerprint=encoder.manifest()['fingerprint'])
    atomic_json(path.with_name(RECEIPT), receipt)


def verify_cache_receipt(path, dataset):
    from .cache_hartford_native import digest
    receipt = json.loads(path.with_name(RECEIPT).read_text())
    if (receipt.get('protocol') != 'hartford-game-one-import-v1'
            or receipt.get('dataset_sha256') != digest(path)
            or receipt.get('encoder_fingerprint') != dataset['encoder']['fingerprint']
            or receipt.get('coverage', {}).get('decklist_games_eligible', 0) <= 0
            or not _sha(receipt.get('common_cohort_sha256'))):
        raise ValueError('No matching decklist import receipt with eligible games')
