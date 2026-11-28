"""Compare matched tactical decisions and completed full games across two policy arms."""
from collections import Counter, defaultdict
import gzip
import json
import re
from pathlib import Path

import numpy as np


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def bootstrap(sums, counts, rng, replicates):
    """Sample independent clusters with replacement and weight by observations."""
    sums, counts = np.asarray(sums, np.float64), np.asarray(counts, np.float64)
    values = np.empty(replicates)
    size = len(sums)
    chunk = max(1, min(256, 1_000_000 // size))
    for offset in range(0, replicates, chunk):
        take = min(chunk, replicates - offset)
        selected = rng.integers(size, size=(take, size))
        values[offset:offset+take] = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)
    return values


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def puzzle_scores(path, partition):
    data = json.loads((path / 'dataset.json').read_bytes())
    if partition not in data['scored_partitions']:
        raise ValueError(f'{partition} was not scored in {path}')
    roots = {}
    for row in records(path / 'scores.jsonl'):
        if row['partition'] != partition or row['prefix_length']:
            continue
        key = row['family'], row['parent_id'], row['variant']
        if key in roots:
            raise ValueError('Duplicate scored root')
        roots[key] = row
    return data, roots


def compare_puzzles(control, treatment, partition, rng, replicates, families=None):
    a, left = puzzle_scores(control, partition)
    b, right = puzzle_scores(treatment, partition)
    for key in ('source_manifest_sha256', 'runtime', 'encoder_fingerprint', 'score_temperature'):
        if a[key] != b[key]:
            raise ValueError(f'Incompatible puzzle arms: {key}')
    if set(left) != set(right):
        raise ValueError('Scored root coverage differs between arms')
    pairs = defaultdict(lambda: defaultdict(list))
    for key in sorted(left):
        l, r = left[key], right[key]
        if l['pair_kind'] != r['pair_kind']:
            raise ValueError('Puzzle variant provenance differs')
        if l['pair_kind'] != 'flip':
            continue
        family, parent, _ = key
        base = family, parent, 'base'
        if base not in left:
            continue
        pair_a = l['accepted_probability'] * left[base]['accepted_probability']
        pair_b = r['accepted_probability'] * right[base]['accepted_probability']
        pairs[family][parent].append([pair_a, pair_b])
    expected = list(families or a['families'])
    if len(set(expected)) != len(expected) or not expected:
        raise ValueError('Comparison requires distinct named families')
    ordinary = defaultdict(lambda: defaultdict(list))
    for key, row in left.items():
        family, parent, _ = key
        ordinary[family][parent].append([row['accepted_probability'], right[key]['accepted_probability']])
    flip_report = paired_family_report(pairs, expected, rng, replicates)
    all_roots = paired_family_report(ordinary, expected, rng, replicates)
    return dict(partition=partition, source_sha256=a['source_manifest_sha256'],
                replay_checkpoint_sha256=a['checkpoint_sha256'], mixed_checkpoint_sha256=b['checkpoint_sha256'],
                metric='probability both verified root choices are accepted under independent policy samples',
                **flip_report, all_informative_roots=dict(metric='accepted probability per verified root',
                                                         **all_roots))


def paired_family_report(pairs, expected, rng, replicates):
    # Subtract checkpoint scores before resampling entire independent parents.
    report, draws, deltas = {}, [], []
    for family in expected:
        groups = pairs[family]
        if not groups:
            report[family] = {'independent_parents': 0}
            continue
        per_parent = np.asarray([np.mean(values, axis=0) for values in groups.values()])
        differences = per_parent[:, 1] - per_parent[:, 0]
        dist = bootstrap(differences, np.ones(len(groups)), rng, replicates)
        delta = float(differences.mean())
        report[family] = dict(independent_parents=len(groups), replay=float(per_parent[:, 0].mean()),
                              mixed=float(per_parent[:, 1].mean()), difference=delta,
                              difference_ci95=interval(dist) if len(groups) >= 2 else None)
        draws.append(dist)
        deltas.append(delta)
    covered = len(draws) == len(expected)
    adequate = covered and all(report[f]['independent_parents'] >= 2 for f in expected)
    return dict(by_family=report, missing_families=[f for f in expected if not pairs[f]],
                equal_family_mean_difference=float(np.mean(deltas)) if covered else None,
                paired_parent_ci95=interval(np.mean(draws, axis=0)) if adequate else None)


def digest_id(value, field):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'Missing or invalid SHA-256 for {field}')
    return value


def runtime_identity(runtime):
    if not isinstance(runtime, dict):
        raise ValueError('Full-game protocol requires a pinned native runtime')
    for field in ('library_sha256', 'binding_sha256', 'encoder_library_sha256', 'schema_sha256'):
        digest_id(runtime.get(field), field)
    # The same library may be mounted at different paths on separate machines.
    return {k: v for k, v in runtime.items() if k != 'library'}


def complete_deck(value):
    """Recognize concrete decklists and content digests independent of display names."""
    if isinstance(value, str):
        return bool(re.fullmatch(r'[0-9a-f]{64}', value))
    if isinstance(value, list):
        return bool(value) and all(isinstance(card, str) and card for card in value)
    if isinstance(value, dict) and value:
        if all(type(n) is int and n > 0 for n in value.values()):
            return True
        return any(complete_deck(value[field]) for field in ('mainboard', 'main', 'cards') if field in value)
    return False


def game_key(row, catalog):
    seed, seat, start = row['seed'], row['learner_seat'], row['starting_player']
    if type(seed) is not int or type(seat) is not int or seat not in (0, 1) or start not in ('P0', 'P1'):
        raise ValueError('Missing native deal, learner seat or starting player')
    opponent = digest_id(row.get('opponent_checkpoint_sha256'), 'opponent checkpoint')
    manifest = digest_id(row.get('deck_manifest_sha256', catalog), 'deck manifest')
    if manifest != catalog or row.get('catalog_sha256', catalog) != catalog:
        raise ValueError('Per-game deck catalogue differs from the pinned protocol')
    if row.get('greedy') or row.get('policy_temperature') != .5:
        raise ValueError('Matched gameplay comparison expects sampled play at temperature 0.5')

    decks = row.get('decks')
    if not isinstance(decks, list) or len(decks) != 2 or not all(decks):
        raise ValueError('Matched games need two ordered decks')
    variants = row.get('deck_variants', row.get('variant_ids'))
    if 'variant_ids' in row and row['variant_ids'] != variants:
        raise ValueError('Inconsistent ordered deck variants')
    if variants is not None and (not isinstance(variants, list) or len(variants) != 2
            or not all(isinstance(v, str) and v for v in variants)):
        raise ValueError('Inconsistent ordered deck variants')
    for i, deck in enumerate(decks):
        if complete_deck(deck):
            continue
        # A family display name is shared by several lists. The evaluator
        # resolves the seat's variant ID using this content-pinned catalogue.
        if not (isinstance(deck, str) and variants and variants[i] != deck):
            raise ValueError('Deck alias needs a variant ID in a pinned catalogue')
    ordered = tuple(json.dumps(d, sort_keys=True, separators=(',', ':'), allow_nan=False) for d in decks)
    return seed, seat, start, ordered, tuple(variants or ()), manifest, opponent


def game_score(row):
    if row.get('adjudicated') or row.get('status') not in ('win', 'loss', 'draw'):
        return None
    if row['status'] == 'draw':
        if row.get('winner_seat') is not None:
            raise ValueError('Draw has a winner')
        return .5
    if type(row.get('winner_seat')) is not int or row['winner_seat'] not in (0, 1):
        raise ValueError('Native game winner missing')
    return float(row['winner_seat'] == row['learner_seat'])


def matched_games(path, learner_sha):
    protocol_path = path.parent / 'protocol.json'
    if not protocol_path.is_file():
        raise ValueError('Full-game logs require a sibling protocol.json with runtime and catalogue hashes')
    protocol = json.loads(protocol_path.read_bytes())
    runtime = runtime_identity(protocol.get('runtime'))
    catalog = digest_id(protocol.get('catalog_sha256'), 'deck catalogue')
    rows = {}
    for row in records(path):
        if 'policy_temperature' not in row and 'temperature' in protocol:
            row['policy_temperature'] = protocol['temperature']
        if learner_sha and row.get('learner_checkpoint_sha256', protocol.get('policy_sha256')) != learner_sha:
            raise ValueError('Full-game learner does not match the scored checkpoint')
        if 'runtime' in row and runtime_identity(row['runtime']) != runtime:
            raise ValueError('Per-game runtime differs from the pinned protocol')
        key = game_key(row, catalog)
        if key in rows:
            raise ValueError('Duplicate game in transfer arm')
        rows[key] = row
    if not rows:
        raise ValueError('No full games supplied')
    return rows, dict(protocol, runtime=runtime)


def compare_games(control, treatment, rng, replicates, replay_sha=None, mixed_sha=None):
    left, pa = matched_games(control, replay_sha)
    right, pb = matched_games(treatment, mixed_sha)
    for field in ('runtime', 'limits', 'catalog_sha256', 'temperature'):
        if pa.get(field) != pb.get(field):
            raise ValueError('Incompatible full-game protocols: ' + field)
    if set(left) != set(right):
        raise ValueError('Full-game arms use different schedules or opponents')
    groups, failures, outcomes = defaultdict(list), Counter(), Counter()
    scores = []
    for key in sorted(left):
        a, b = left[key], right[key]
        qa, qb = game_score(a), game_score(b)
        for arm, value in (('replay', qa), ('mixed', qb)):
            category = {None:'incomplete', 0.:'loss', .5:'draw', 1.:'win'}[value]
            outcomes[arm + '/' + category] += 1
        block = a.get('block_id', a.get('deal_id', key[0]))
        if block != b.get('block_id', b.get('deal_id', key[0])):
            raise ValueError('Deal block differs between matched arms')
        if qa is None or qb is None:
            for label, q, row in [('replay', qa, a), ('mixed', qb, b)]:
                if q is None:
                    failures[label + '/' + str(row.get('reason') or row['status'])] += 1
            continue
        groups[block].append(qb - qa)
        scores.append((qa, qb))
    n = len(scores)
    missing = len(left) - n
    total = sum(sum(v) for v in groups.values())
    ci = None
    if len(groups) >= 2:
        dist = bootstrap([sum(v) for v in groups.values()], [len(v) for v in groups.values()], rng, replicates)
        ci = interval(dist)
    return dict(matched_games=len(left), both_natural=n, incomplete_pairs=missing, by_failure=dict(failures), outcomes=dict(outcomes),
                matched_deal_blocks=len(groups),
                replay_score=float(np.mean([s[0] for s in scores])) if n else None,
                mixed_score=float(np.mean([s[1] for s in scores])) if n else None,
                score_difference=total/n if n else None, paired_block_ci95=ci,
                all_scheduled_difference_bounds=[(total-missing)/len(left), (total+missing)/len(left)])
