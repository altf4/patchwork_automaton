"""Aggregate versioned blunder evidence by game and by policy seat."""
from collections import Counter


def _role_counts(seats, learner_seat):
    learner, opponent = ('P0', 'P1') if learner_seat in (0, 'P0') else ('P1', 'P0')
    return {'learner': seats[learner], 'opponent': seats[opponent], 'table': seats[learner] + seats[opponent]}


def _counts(row):
    evidence = row.get('blunders')
    seat = row.get('learner_seat')
    if type(seat) not in (int, str) or seat not in (0, 1, 'P0', 'P1') or not isinstance(evidence, dict):
        return None
    events = evidence.get('events')
    if (type(evidence.get('version')) is not int or evidence['version'] not in (1, 2, 3, 4, 5, 6, 7)
            or evidence.get('available') is False or not isinstance(events, list)):
        return None
    seats = {'P0': Counter(), 'P1': Counter()}
    for event in events:
        if (not isinstance(event, dict) or event.get('seat') not in ('P0', 'P1')
                or not isinstance(event.get('kind'), str) or not event['kind']):
            return None
        seats[event['seat']][event['kind']] += 1
    return _role_counts(seats, seat)


def _cast_counts(row):
    coverage = row['blunders'].get('cast_coverage')
    if not isinstance(coverage, dict):
        return None
    seats = {}
    for seat in ('P0', 'P1'):
        data = coverage.get(seat)
        if not isinstance(data, dict):
            return None
        total, supported = data.get('policy_casts'), data.get('supported_casts')
        if type(total) is not int or type(supported) is not int or not 0 <= supported <= total:
            return None
        seats[seat] = Counter(policy_casts=total, supported_casts=supported)
    return _role_counts(seats, row['learner_seat'])


def summarize_blunders(rows):
    """Each complete scored game contributes one denominator unit to each role."""
    coverage = dict(scheduled_games=0, scored_games=0, incomplete_games=0, unavailable_games=0)
    counts = {name: Counter() for name in ('learner', 'opponent', 'table')}
    casts = {name: Counter() for name in counts}
    games_with_cast_coverage = 0
    native_combat_games = 0
    version = None
    zero = Counter()
    for row in rows:
        coverage['scheduled_games'] += 1
        status = row.get('status')
        if row.get('adjudicated') or (status is not None and status not in ('win', 'loss', 'draw')):
            coverage['incomplete_games'] += 1
            continue
        game = _counts(row) if status is not None else None
        if game is None:
            coverage['unavailable_games'] += 1
            continue
        current_version = row['blunders']['version']
        if version is not None and version != current_version:
            raise ValueError('Cannot combine games measured with different blunder rules')
        version = current_version
        coverage['scored_games'] += 1
        native_combat_games += row['blunders'].get('native_combat') is True
        for name, kinds in game.items():
            counts[name].update(kinds)
            zero[name] += not kinds
        cast_counts = _cast_counts(row)
        if cast_counts is not None:
            games_with_cast_coverage += 1
            for name, totals in cast_counts.items():
                casts[name].update(totals)
    result = dict(version=version or 7, coverage=coverage)
    if result['version'] >= 3:
        result['native_combat_games'] = native_combat_games
    games = coverage['scored_games']
    for name, by_kind in counts.items():
        total = by_kind.total()
        policy = casts[name]['policy_casts'] if games_with_cast_coverage else None
        supported = casts[name]['supported_casts'] if games_with_cast_coverage else None
        result[name] = dict(games=games, total=total, blunders_per_game=total/games if games else None,
                            zero_blunder_games=zero[name], by_kind=dict(sorted(by_kind.items())),
                            cast_coverage=dict(games=games_with_cast_coverage,
                                unavailable_games=games-games_with_cast_coverage, policy_casts=policy,
                                supported_casts=supported, supported_fraction=supported/policy if policy else None))
    return result
