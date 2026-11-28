"""Matched game-one registrations, schedules and inference for Hartford deck visibility."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from ..baselines.standard_decks import HARTFORD_DECKS, standard_deck
from ..core import CardSpec, DeckSpec
from ..rl.hartford_ab import HISTORICAL_VERSIONS, training_schedule
from ..rl.hartford_schedule import training_seed_bounds
from .native_ppo_experiment import DECKLIST_PROTOCOL as PROTOCOL, digest_object

ARMS = ('Control', 'A', 'B', 'C')
FROZEN_OPPONENTS = (0, *HISTORICAL_VERSIONS)
OPPONENT_NAMES = {0: 'v6-parent', **{n: f'identity-{n - 1000}' for n in HISTORICAL_VERSIONS}}
CONTRASTS = (('A', 'Control'), ('B', 'A'), ('C', 'A'), ('B', 'C'))

# Each pair has identical mana and differs by one spell. Give validation and
# test different mana bases; none of the twelve mainboards is used to train.
_VARIANTS = {
    'four-color-control': ('Blood Crypt', 'Swamp', 'Pest Control', 'Duress'),
    'dimir-midrange': ('Watery Grave', 'Island', 'Shoot the Sheriff', 'Requiting Hex'),
    'izzet-prowess': ('Steam Vents', 'Mountain', 'Magic Damper', 'Opt'),
}


def registrations():
    pools = {'training': {}, 'validation': {}, 'test': {}}
    for deck_id, row in HARTFORD_DECKS.items():
        cards = {c['name']: c['quantity'] for c in row['mainboard']}
        pools['training'][deck_id] = cards
        if deck_id not in _VARIANTS:
            continue
        dual, basic, spell, replacement = _VARIANTS[deck_id]
        for amount, phase in enumerate(('validation', 'test'), 1):
            for has_spell in (True, False):
                modified = Counter(cards)
                modified[dual] -= amount
                modified[basic] += amount
                if not has_spell:
                    modified[spell] -= 1
                    modified[replacement] += 1
                if min(modified.values()) < 0 or sum(modified.values()) != 60:
                    raise ValueError('Invalid held-out Hartford registration')
                name = f"{deck_id}-{phase}-{'with' if has_spell else 'without'}"
                pools[phase][name] = dict(+modified)
    hashes = [digest_object(cards) for pool in pools.values() for cards in pool.values()]
    if len(hashes) != len(set(hashes)):
        raise ValueError('A complete mainboard appears more than once in the experiment')
    return pools


def decks_for_game(game):
    if game.get('deck_catalog') != 'decklist-holdout':
        return [standard_deck(d, catalog=game.get('deck_catalog', 'standard')) for d in game['decks']]
    pools = registrations()
    cards = pools[game['evaluation_phase']]
    return [DeckSpec(tuple(CardSpec(name, n) for name, n in sorted(cards[d].items())), d)
            for d in game['decks']]


def register_plan(seeds, evaluation_seed, deals, rounds, candidates):
    if (len(set(seeds)) != len(seeds) or len(seeds) < 3 or type(deals) is not int or deals < 1
            or type(rounds) is not int or not 2 <= rounds <= 50 or not candidates
            or list(candidates) != sorted(set(candidates))
            or any(type(n) is not int or not 2 <= n <= rounds for n in candidates)):
        raise ValueError('Expected at least three distinct seeds, positive deals and valid candidate rounds')
    pools = registrations()
    ranges = [training_seed_bounds(rounds=rounds, seed=seed) for seed in seeds]
    eval_span = sum(len(pools[phase])**2 * 2 * deals for phase in ('validation', 'test'))
    from ..rl.hartford_schedule import MAX_GAME_SEED
    if type(evaluation_seed) is not int or not 0 <= evaluation_seed <= MAX_GAME_SEED - eval_span + 1:
        raise ValueError('Invalid evaluation seed range')
    ranges.append((evaluation_seed, evaluation_seed + eval_span - 1))
    if any(a[1] >= b[0] for a, b in zip(sorted(ranges), sorted(ranges)[1:])):
        raise ValueError('Training and evaluation seed ranges must be disjoint')
    return dict(protocol=PROTOCOL, arms=list(ARMS), seeds=list(seeds), evaluation_seed=evaluation_seed,
        deals_per_matchup_and_seat=deals, candidates=list(candidates), rounds=rounds,
        frozen_opponent_versions=list(FROZEN_OPPONENTS),
        validation_games_per_candidate=len(FROZEN_OPPONENTS)*4*deals*len(pools['validation'])**2,
        test_games_per_run=len(FROZEN_OPPONENTS)*4*deals*len(pools['test'])**2,
        training_decks=list(pools['training']),
        decklist_hashes={phase: {d: digest_object(c) for d,c in pool.items()} for phase,pool in pools.items()},
        rewards=dict(win=1., loss=-1., draw=0.), games_per_round=1000,
        opponent_recipe='diverse', opponent_inputs='Control for historical, scripted and frozen parent',
        selection='highest full-game validation win rate on common complete deal pairs, earliest tie',
        ci_method='crossed bootstrap of training seeds and within-matchup seat-stratified deals, holding opponents and starts together')


def training_rows(config, number):
    rows = training_schedule(tuple(config['training_decks']), round_id=number,
                             seed=config['seed'], recipe='diverse')
    for row in rows:
        mode = config['visibility_mode']
        opponent = mode if row['opponent_version'] == number - 1 else 'Control'
        row.update(outcome_only=True, decklist_modes=seat_modes(row['learner_seat'], mode, opponent))
    return rows


def seat_modes(seat, learner, opponent):
    modes = [opponent, opponent]
    modes[seat] = learner
    return modes


def eval_rows(plan, phase, mode, number, focal_sha, opponent_sha, *, opponent_version=0):
    if phase not in ('validation', 'test') or mode not in ARMS:
        raise ValueError('Invalid evaluation phase or visibility arm')
    if opponent_version not in plan['frozen_opponent_versions']:
        raise ValueError('Opponent is outside the registered panel')
    pool = sorted(plan['decklist_hashes'][phase])
    deals = plan['deals_per_matchup_and_seat']
    offset = 0 if phase == 'validation' else 2 * deals * len(plan['decklist_hashes']['validation'])**2
    opponent_index = plan['frozen_opponent_versions'].index(opponent_version)
    first_index = opponent_index * len(pool)**2 * 4 * deals
    rows = []
    for i, (learner, opponent, seat, _) in enumerate(product(pool, pool, range(2), range(deals))):
        seed = plan['evaluation_seed'] + offset + i
        decks = [opponent, opponent]
        decks[seat] = learner
        for start in range(2):
            index = first_index + 2 * i + start
            rows.append(dict(index=index, seed=seed, pairing=sorted(decks),
                decks=decks, learner_deck=learner, opponent_deck=opponent, learner_seat=seat,
                starting_player=f'P{start}', partition='evaluation', evaluation_phase=phase,
                deck_catalog='decklist-holdout', behavior_version=number, opponent_version=opponent_version,
                opponent_kind='frozen_neural', outcome_only=True, learner_checkpoint_sha256=focal_sha,
                opponent_checkpoint_sha256=opponent_sha, decklist_modes=seat_modes(seat, mode, 'Control')))
    return rows


def game_matrix(rows):
    """Retain each deal's full panel of paired play/draw results in a fixed order."""
    result = defaultdict(dict)
    assignments = set(product(FROZEN_OPPONENTS, ('P0', 'P1')))
    for row in rows:
        key = (row['learner_deck'], row['opponent_deck'], row['learner_seat'], row['seed'])
        assignment = (row['opponent_version'], row['starting_player'])
        if assignment not in assignments or assignment in result[key]:
            raise ValueError('Duplicate or invalid opponent/play/draw assignment')
        result[key][assignment] = None if row.get('adjudicated') else int(row['learner_won'])
    if not result or any(set(group) != assignments for group in result.values()):
        raise ValueError('Incomplete frozen opponent panel or play/draw pair')
    return {key: (None if None in group.values() else
                  tuple((group[version, 'P0'] + group[version, 'P1']) / 2 for version in FROZEN_OPPONENTS))
            for key, group in result.items()}


def matched_keys(matrices):
    keys = set(next(iter(matrices.values())))
    if any(set(matrix) != keys for matrix in matrices.values()):
        raise ValueError('Evaluation schedules differ across candidates, seeds or arms')
    return sorted(k for k in keys if all(matrix[k] is not None for matrix in matrices.values()))


def select_checkpoint(candidates):
    matrices = {n: game_matrix(rows) for n, rows in candidates.items()}
    keys = matched_keys(matrices)
    if not keys:
        raise ValueError('No complete validation deals shared by every candidate')
    rates = {n: float(np.mean([matrices[n][k] for k in keys])) for n in matrices}
    return dict(round=max(sorted(rates), key=rates.get), win_rates={str(n): rate for n,rate in rates.items()}, included_deals=len(keys),
                excluded_deals=len(next(iter(matrices.values()))) - len(keys))


def paired_report(plan, outcomes, *, resamples=2000, seed=42):
    """Resample shared deals and training seeds independently, keeping both starts together."""
    if type(resamples) is not int or resamples < 1:
        raise ValueError('Positive bootstrap replicate count required')
    if set(outcomes) != set(product(plan['seeds'], ARMS)):
        raise ValueError('Missing or duplicate arm/seed evaluations')
    matrices = {point: game_matrix(rows) for point, rows in outcomes.items()}
    keys = matched_keys(matrices)
    if not keys:
        raise ValueError('No complete test deals shared by every arm and training seed')
    # Training seed, arm, matched deal, opponent. Both starts contribute equally.
    panel = np.asarray([[[matrices[s, arm][k] for k in keys] for arm in ARMS]
                       for s in plan['seeds']])
    panel_mean = panel.mean(axis=-1)
    rng = np.random.default_rng(seed)
    def estimate(indices, data=panel_mean):
        if not len(indices):
            return None
        strata = defaultdict(list)
        for i in indices:
            strata[keys[i][:3]].append(i)
        # Keep memory bounded when the predeclared evaluation budget grows.
        samples = np.empty((resamples, len(ARMS)))
        for start in range(0, resamples, 64):
            size = min(64, resamples - start)
            training = rng.integers(len(data), size=(size, len(data)))
            total = np.zeros((size, len(ARMS)))
            for group in strata.values():
                deals = rng.choice(group, size=(size, len(group)))
                total += data[training[:, :, None], :, deals[:, None, :]].sum(axis=(1,2))
            samples[start:start+size] = total / (len(data)*len(indices))
        means = data[:, :, indices].mean(axis=(0, 2))
        differences = {}
        for upper, lower in CONTRASTS:
            a,b = ARMS.index(upper),ARMS.index(lower)
            differences[f'{upper} minus {lower}'] = dict(difference=float(means[a]-means[b]),
                ci95=np.quantile(samples[:,a]-samples[:,b], [.025, .975]).tolist())
        return dict(deals=len(indices), win_rates=dict(zip(ARMS, means.tolist())), differences=differences)
    expected = next(iter(matrices.values()))
    cells = sorted(set(k[:2] for k in expected))
    return dict(protocol=PROTOCOL, training_seeds=plan['seeds'], bootstrap_seed=seed, resamples=resamples,
        ci_method=plan['ci_method'], scheduled_deals=len(expected), included_deals=len(keys),
        adjudicated_games={f'{s}/{a}': dict(Counter(row.get('reason', 'unknown') for row in rows
                                                       if row.get('adjudicated')))
                           for (s,a), rows in outcomes.items()},
        excluded_deals=len(expected)-len(keys), overall=estimate(range(len(keys))),
        by_opponent={OPPONENT_NAMES[v]: estimate(range(len(keys)), panel[:,:,:,i])
                     for i,v in enumerate(FROZEN_OPPONENTS)},
        by_seat={f'P{seat}': estimate([i for i,k in enumerate(keys) if k[2] == seat]) for seat in range(2)},
        by_matchup=[dict(learner=a, opponent=b, estimate=estimate([i for i,k in enumerate(keys) if k[:2]==(a,b)]))
                    for a,b in cells])
