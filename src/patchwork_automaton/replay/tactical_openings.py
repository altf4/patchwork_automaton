"""Exact opening-hand decisions for a two-turn development objective.

The actor observes their hand and starting seat. Marginalize over every
compatible generated shell, weighted by its probability of showing this hand.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, prod
import random

from .tactical_setup import Setup, SetupRejected, apply_action, open_game

FAMILIES = ('mulligan', 'bottom')
LAND_TOTALS = (19, 22, 25, 27)
LAND_OFFSETS = range(-3, 4)
CREATURE_OFFSETS = range(-4, 5)
# Native single-pip creatures: (name, total cost). Each shell changes the
# colors, early curve, role cards, land ratio, and distribution of each color.
BODIES = {
    'Forest': (('Ankle Biter',1), ('Bear Cub',2), ('Grizzly Bears',2)),
    'Mountain': (('Goblin Piker',2), ('Swab Goblin',2), ('Hill Giant',4)),
    'Plains': (('Savannah Lions',1), ("Healer's Hawk",1), ("Bishop's Soldier",2)),
    'Swamp': (('Diregraf Ghoul',1), ('Squirrelanoids',1), ('Highborn Vampire',4)),
    'Island': (('Piranha Fly',2), ('Landscape Painter',2), ('Daring Thunder-Thief',4)),
}


def generate_opening(runtime, seed, family):
    rng = random.Random(seed)
    colors = rng.sample(tuple(BODIES), 2)
    creatures = [rng.choice(BODIES[c]) for c in colors]
    if all(cost > 2 for _,cost in creatures):
        raise SetupRejected('No early development role in sampled curve')
    lands = rng.choice(LAND_TOTALS)
    first = lands // 2 + rng.choice(LAND_OFFSETS)
    early = (60 - lands) // 2 + rng.choice(CREATURE_OFFSETS)
    names = [*colors, *(name for name, _ in creatures)]
    deck = [name for name, n in zip(names, (first, lands-first, early, 60-lands-early))
            for _ in range(n)]
    # Initial object IDs must not identify the hidden counts of each card.
    random.Random(f'opening-object-order-{seed}').shuffle(deck)
    seat = rng.randrange(2)
    decks = [[], []]
    decks[seat] = deck
    decks[1-seat] = [rng.choice(tuple(BODIES))] * 60
    actor = f'P{seat}'
    setup = Setup(seed, rng.choice(('P0','P1')), decks, [],
                  dict(family=family, roles=names, structure=f'{lands} lands / {creatures[0][1]} and {creatures[1][1]} mana'))
    with open_game(runtime, setup) as (game, raw):
        while True:
            if raw['actor'] == actor and raw['decision'] == family:
                return setup
            if raw['decision'] != 'mulligan':
                raise SetupRejected('Opening boundary unreachable')
            kind = 'Mulligan' if family == 'bottom' and raw['actor'] == actor else 'Keep'
            move = next(a for a in raw['actions'] if a['kind'] == kind)
            setup.actions.append(move)
            raw = apply_action(game, raw, move)


@lru_cache(maxsize=2048)
def samples(counts, size):
    """Multivariate hypergeometric outcomes and their integer multiplicities."""
    total = comb(sum(counts), size)
    rows = []
    # Eliminate the fourth loop; most integer vectors cannot sum to size.
    for a,b,c in product(*(range(min(n, size)+1) for n in counts[:3])):
        d = size-a-b-c
        if 0 <= d <= counts[3]:
            draw = a,b,c,d
            rows.append((draw, prod(comb(n,k) for n,k in zip(counts,draw))))
    return rows, total


def _cover(unseen, hand, roles, draws):
    """Subsets of drawn cards that supply at least one of each missing role."""
    missing = [i for i in roles if not hand[i]]
    total = sum(unseen)
    # Inclusion–exclusion over at most four required card types.
    return sum((-1) ** n * comb(total - sum(unseen[i] for i in absent), draws)
               for n in range(len(missing) + 1) for absent in combinations(missing, n))


@lru_cache(maxsize=65536)
def _development_hits(hand, unseen, costs, draws):
    # Both creatures require a single colored pip. One matching land and
    # creature are sufficient for a one-drop. For a two-drop, subtract draws
    # with exactly one land in total. The intersection of the two creatures'
    # casting events necessarily includes two lands of different colors.
    if any(cost <= 2 and hand[i] and hand[2 + i] and sum(hand[:2]) >= cost
           for i, cost in enumerate(costs)):
        return comb(sum(unseen), draws)
    successes = 0
    for i, cost in enumerate(costs):
        if cost > 2:
            continue
        successes += _cover(unseen, hand, (i, 2 + i), draws)
        if cost == 2 and sum(hand[:2]) <= 1:
            # With a land in hand, only an already-held matching land can make
            # this exception. With none in hand, draw one matching land.
            need_land = int(not sum(hand[:2]))
            if draws >= need_land and (hand[i] or need_land):
                spell_draws = draws - need_land
                only_spells = comb(sum(unseen[2:]), spell_draws)
                if not hand[2 + i]:
                    only_spells -= comb(unseen[3 - i], spell_draws)
                successes -= (unseen[i] if need_land else 1) * only_spells
    if max(costs) <= 2:
        successes -= _cover(unseen, hand, (0, 1, 2, 3), draws)
    return successes


def develop(hand, unseen, costs, draws):
    return _development_hits(hand, unseen, costs, draws) / comb(sum(unseen), draws)


def _redraw_hits(counts, costs, draws):
    # A fresh seven always has a redundant card: two copies of each land
    # and one copy of each creature suffice for *every* subsequent draw.
    # Bottoming that redundant card preserves every development outcome.
    return _development_hits((0, 0, 0, 0), counts, costs, 7 + draws)


def redraw_value(counts, costs, draws):
    return _redraw_hits(counts, costs, draws) / comb(sum(counts), 7 + draws)


def _count_vectors():
    for lands, land_delta, creature_delta in product(LAND_TOTALS, LAND_OFFSETS, CREATURE_OFFSETS):
        land = lands // 2 + land_delta
        creature = (60 - lands) // 2 + creature_delta
        yield land, lands - land, creature, 60 - lands - creature


@lru_cache(maxsize=8192)
def opening_scores(hand_names, draws, family):
    """Exact posterior expectations for the visible seven cards on play/draw."""
    observed = Counter(hand_names)
    alternatives = Counter()
    for colors in permutations(BODIES, 2):
        for creatures in product(*(BODIES[c] for c in colors)):
            names = (*colors, *(name for name, _ in creatures))
            costs = tuple(cost for _, cost in creatures)
            if min(costs) > 2 or not observed.keys() <= set(names):
                continue
            # All ordered color pairs and role-card choices have equal prior
            # probability. Several names may imply the same missing role.
            hand = tuple(observed[name] for name in names)
            bottom_names = tuple(name if n else '' for name, n in zip(names, hand))
            alternatives[costs, hand, bottom_names] += 1
    hits = Counter()
    mass = 0
    for counts in _count_vectors():
        for (costs, hand, bottom_names), multiplicity in alternatives.items():
            # The common denominator C(60,7) cancels when conditioning the
            # equal-probability generator proposals on this seven-card hand.
            weight = multiplicity * prod(comb(n, h) for n, h in zip(counts, hand))
            if not weight:
                continue
            mass += weight
            unseen = tuple(n - h for n, h in zip(counts, hand))
            if family == 'mulligan':
                hits['Keep'] += weight * _development_hits(hand, unseen, costs, draws)
                hits['Mulligan'] += weight * _redraw_hits(counts, costs, draws)
            else:
                for i, name in enumerate(bottom_names):
                    if name:
                        kept = tuple(h - int(j == i) for j, h in enumerate(hand))
                        hits[name] += weight * _development_hits(kept, unseen, costs, draws)
    if not mass:
        raise SetupRejected('Visible hand outside the procedural opening distribution')
    return {key: (Fraction(value, mass * (comb(60, 7 + draws) if key == 'Mulligan' else comb(53, draws))),
                  7 if key == 'Keep' else 6)
            for key, value in hits.items()}


def solve_opening(game, raw, family, *, setup=None, select_action=None):
    actor = raw['actor']
    if raw['decision'] != family or family not in FAMILIES:
        raise SetupRejected('Unrecognized opening prompt')
    held = {o['id']: o['name'] for o in raw['objects'] if o['zone'] == 'Hand' and o['owner'] == actor}
    if len(held) != 7 or raw['players'][int(actor[1])]['library_count'] != 53:
        raise SetupRejected('Expected a seven-card opening from a sixty-card deck')
    draws = 1 if raw['active'] == actor else 2
    posterior = opening_scores(tuple(sorted(held.values())), draws, family)
    menu = [a for a in raw['actions'] if a['kind'] != 'Concede']
    expected_kind = {'Keep', 'Mulligan'} if family == 'mulligan' else {'Bottom'}
    if {a['kind'] for a in menu} != expected_kind:
        raise SetupRejected('Unexpected opening menu for this family')
    exact = [posterior[held[a['card']] if a['kind'] == 'Bottom' else a['kind']] for a in menu]
    best = max(exact)
    accepted = [a for a, score in zip(menu, exact) if score == best]
    scores = [(float(probability), size) for probability, size in exact]
    move = select_action(raw, menu) if select_action else accepted[0]
    if move not in menu:
        raise ValueError('Selected action outside opening menu')
    with game.clone() as fork:
        apply_action(fork, raw, move)
    if select_action:
        return dict(status='sampled', score=scores[menu.index(move)], witness=[move], native_outcome=None)
    labels = [dict(prefix=[], actor=actor, decision=family, graded_actions=menu, accepted_actions=accepted)]
    categories = sorted({('bottom_land' if held[a['card']] in BODIES else 'bottom_spell')
                         if a['kind'] == 'Bottom' else a['kind'] for a in accepted})
    return dict(status='verified', actor=actor, decision=family, offered_actions=menu,
                accepted_actions=accepted, categories=categories, labels=labels if len(accepted)<len(menu) else [],
                score=scores[menu.index(move)], action_scores=scores, witness=[move], nodes=len(menu),
                objective='maximize probability of casting a creature by turn two across shells conditioned on the visible hand, then hand size; at most one further mulligan')
