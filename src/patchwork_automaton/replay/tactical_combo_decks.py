"""Discover compatible Standard packages and build reproducible sixty-card shells."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import random
import re

from .tactical_card_roles import LANDS, named_card, role_cards
from .tactical_spell_roles import spell_candidates
from .tactical_standard_pool import standard_combat_pool, standard_role_cards


SHELLS = ('pressure', 'selection', 'interaction')
MECHANISMS = ('life_feedback', 'tap_untap', 'cast_triggers', 'spell_copy', 'sacrifice_recursion')


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Package:
    mechanism: str
    engine: str
    partner: str
    vessel: str | None = None

    @property
    def names(self):
        return (self.engine, self.partner, self.vessel) if self.vessel else (self.engine, self.partner)

    @property
    def key(self):
        return fingerprint(sorted(named_card(n).oracle_id for n in self.names))


@lru_cache(maxsize=1)
def packages():
    """Keep complete interacting pairs. Related cards succeed or fail together in native play."""
    cards = [c for c in standard_role_cards() if c.layout == 'normal' and c.ordinary_cost]
    creatures = [c for c in cards if 'Creature' in c.type_line]
    gain = [c for c in creatures if re.search(r'^Whenever an opponent loses life, you gain that much life', c.oracle_text, re.M)]
    drain = [c for c in creatures if re.search(r'^Whenever you gain life, (?:each|target) opponent loses (?:1|that much) life', c.oracle_text, re.M)]
    pingers = [c for c in creatures if re.search(r'^\{T\}: .*deals \d+ damage to each opponent\.', c.oracle_text, re.M)
               and 'untap this creature' in c.oracle_text]
    casters = [c for c in creatures if re.search(r'^Whenever you cast (?:a noncreature|an instant or sorcery) spell, [^.]*deals \d+ damage to each opponent', c.oracle_text, re.M)]
    fuel = [c for c in (*spell_candidates('burn_any'), *spell_candidates('pump')) if c.mana_value <= 3]
    copiers = [c for c in cards if 'Instant' in c.type_line and
               re.search(r'copy target instant or sorcery spell', c.oracle_text, re.I)]
    burns = spell_candidates('burn_any')
    result = []
    for mechanism, engines, partners in (
        ('life_feedback', gain, drain), ('tap_untap', pingers, fuel),
        ('cast_triggers', casters, fuel), ('spell_copy', copiers, burns),
    ):
        for engine in engines:
            for partner in partners:
                if len(set(engine.lands + partner.lands)) <= 2:
                    result.append(Package(mechanism, engine.name, partner.name))
    deaths = [c for c in creatures if re.search(r'^Whenever (?:this creature or another creature you control|a creature) dies, target opponent loses \d+ life', c.oracle_text, re.M)]
    vessels = [c for c in creatures if re.search(r'^(?:\{\d+\}, )?Sacrifice this creature: (?:Draw a card\.|Destroy up to one|Creatures you control)', c.oracle_text, re.M)]
    returns = [c for c in recovery_cards() if c.oracle_text.startswith('Return target creature card from your graveyard to the battlefield.') and c.mana_value <= 4]
    for death in deaths:
        for returner in returns:
            for vessel in vessels:
                if len(set(death.lands + returner.lands + vessel.lands)) <= 2:
                    result.append(Package('sacrifice_recursion', death.name, returner.name, vessel.name))
    return tuple(result)


@lru_cache(maxsize=1)
def _package_names():
    return frozenset(n for g in packages() for n in g.names)


@lru_cache(maxsize=1)
def selectors():
    return tuple(c for c in standard_role_cards() if c.ordinary_cost and c.mana_value <= 3
                 and re.match(r'Look at the top (?:two|three|four) cards of your library\. Put one of them into your hand', c.oracle_text)
                 and any(t in c.type_line for t in ('Instant', 'Sorcery')))


@lru_cache(maxsize=1)
def chip_cards():
    return tuple(c for c in standard_combat_pool() if c.passive and c.combat_profile == 'intrinsic'
                 and 1 <= c.mana_value <= 3 and 1 <= c.power <= 3 and c.toughness >= 1
                 and not set(c.combat_keywords) & {'defender', 'double strike', 'lifelink'} and c.name not in _package_names())


@lru_cache(maxsize=1)
def recovery_cards():
    return tuple(c for c in role_cards('reanimate') if c.layout == 'normal' and c.mana_value <= 5 and
                 re.search(r'(?:^|\n)Return target creature card from your graveyard to the battlefield', c.oracle_text))


@lru_cache(maxsize=1)
def point_removal():
    return tuple(c for c in spell_candidates('destroy') if c.mana_value <= 4 and
                 c.oracle_text.lower().startswith('destroy target creature') and c.name not in _package_names())


@lru_cache(maxsize=1)
def support():
    bodies = [c for c in standard_combat_pool() if c.passive and c.mana_value <= 6 and c.power >= 1]
    return {
        'early': tuple(c for c in bodies if c.mana_value <= 2),
        'threat': tuple(c for c in bodies if c.mana_value >= 3),
        'selection': tuple({c.name: c for c in (*selectors(), *role_cards('draw')) if c.mana_value <= 4}.values()),
        'answers': tuple(c for c in role_cards('removal') if c.mana_value <= 4),
        'protection': tuple(c for c in spell_candidates('protect') if c.mana_value <= 3),
    }


def choose_package(rng, mechanism=None):
    pool = packages()
    mechanism = mechanism or rng.choice(MECHANISMS)
    return rng.choice([pkg for pkg in pool if pkg.mechanism == mechanism])


def _deck(rng, colors, required, style):
    counts = Counter()
    for name, n in required.items():
        counts[name] = n
    basic_count = rng.choice({'pressure': (22, 23), 'selection': (23, 24), 'interaction': (24, 25)}[style])
    plans = {'pressure': ('early', 'early', 'threat', 'early', 'answers'),
             'selection': ('selection', 'early', 'selection', 'threat', 'answers'),
             'interaction': ('answers', 'early', 'protection', 'threat', 'answers')}
    plan = plans[style]
    pools = {key: [c.name for c in candidates if set(c.lands) <= set(colors) and c.name not in _package_names()]
             for key, candidates in support().items()}
    slot = 0
    while sum(counts.values()) < 60 - basic_count:
        role = plan[slot % len(plan)]
        candidates = [n for n in pools[role] if n not in counts]
        if not candidates:
            candidates = [n for n in pools['early'] + pools['threat'] if n not in counts]
        name = rng.choice(candidates)
        counts[name] = min(rng.randint(2, 4), 60 - basic_count - sum(counts.values()))
        slot += 1
    # Distribute sources by the pips in the whole list, with a floor for each color.
    pips = {land: 1 + sum(n * named_card(card).mana_cost.count('{' + sym + '}') for card, n in counts.items())
            for sym, land in zip('WUBRG', LANDS) if land in colors}
    for land in pips:
        counts[land] = min(5, basic_count // len(pips))
    for _ in range(basic_count - sum(counts[n] for n in pips)):
        counts[max(pips, key=lambda land: pips[land] / (counts[land] + 1))] += 1
    return tuple(sorted(counts.elements()))


@dataclass(frozen=True)
class Build:
    deck: tuple
    style: str
    chip: str
    selector: str
    recover: str | None
    protection: str | None


@lru_cache(maxsize=512)
def build(pkg, style, number):
    """Deck membership is independent of shuffle, opponent, tactical family and seat."""
    rng = random.Random(fingerprint([pkg.key, style, number]))
    core = [named_card(n) for n in pkg.names]
    colors = {land for c in core for land in c.lands}
    choice = [s for s in selectors() if set(s.lands) <= colors] or [
        s for s in selectors() if len(colors | set(s.lands)) <= 3]
    selector = rng.choice(choice)
    colors.update(selector.lands)
    chip = rng.choice([c for c in chip_cards() if set(c.lands) <= colors])
    colors.update(chip.lands)
    recovery = [c for c in recovery_cards() if set(c.lands) <= colors and c.name not in _package_names()]
    recover = rng.choice(recovery).name if recovery else None
    required = {c.name: rng.choice((3, 4)) for c in core}
    required.update({chip.name: rng.randint(2, 4), selector.name: rng.randint(2, 3)})
    if recover:
        required[recover] = 2
    protection = [c for c in support()['protection'] if set(c.lands) <= colors and c.name not in _package_names()]
    protect = rng.choice(protection).name if protection else None
    if protect:
        required[protect] = 2 if style != 'interaction' else 4
    return Build(_deck(rng, colors, required, style), style, chip.name, selector.name, recover, protect)


def opponent(rng):
    style = rng.choice(SHELLS)
    removal = rng.choice(point_removal())
    colors = set(removal.lands) | {rng.choice(LANDS)}
    chip = rng.choice([c for c in chip_cards() if set(c.lands) <= colors])
    return _deck(rng, colors, {chip.name: 4, removal.name: 3}, style), chip.name, removal.name


@lru_cache(maxsize=1)
def _card_roles():
    return {c.name: role for role, cards in support().items() for c in cards}


def combo_groups(decks, side, pkg):
    own = Counter(decks[side])
    if not all(own[n] for n in pkg.names):
        raise ValueError('Declared combo package is absent from the pilot deck')
    for deck in decks:
        counts = Counter(deck)
        if len(deck) != 60 or any(n > 4 and name not in LANDS for name, n in counts.items()):
            raise ValueError('Invalid sixty-card combo matchup')
    # Excluding all other catalogued package identities prevents a held-out pair
    # from quietly appearing in either deck as support for a training package.
    if (set(own) & _package_names() != set(pkg.names)
            or set(decks[1-side]) & _package_names()):
        raise ValueError('The matchup contains undeclared package pieces')
    build_key = fingerprint(sorted(own.items()))
    # Same color, curve and functional mix stay together even after a card swap.
    profile = Counter()
    categories = _card_roles()
    for name, count in own.items():
        card = named_card(name)
        category = name if name in LANDS else ('core' if name in _package_names() else categories.get(name, 'utility'))
        profile[category, card.mana_value] += count
    shell_key = fingerprint([pkg.key, sorted((role, cost, n) for (role, cost), n in profile.items())])
    return dict(mechanism=pkg.mechanism, package=pkg.key, deck=build_key, build_group=shell_key,
                opponent=fingerprint(sorted(Counter(decks[1-side]).items())))


def combo_partition(meta, holdout):
    # Test reserves whole packages, validation reserves builds of training-eligible packages.
    if int(meta['package'][:8], 16) % 5 == 0:
        part, axis = 'test', 'combo_package'
    elif int(meta['build_group'][:8], 16) % 5 == 0:
        part, axis = 'validation', 'combo_build'
    else:
        part, axis = 'training', 'neither'
    if holdout and any(holdout.by_name[n] not in ('training', part) for n in meta['roles']):
        return None, None
    return part, axis
