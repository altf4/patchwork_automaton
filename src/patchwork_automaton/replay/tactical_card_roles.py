"""Catalogue queries shared by seeded tactical generators.

Queries propose cards with the relevant printed effect. RustMage separately
checks legal targets, affordability, choices, and their actual consequences.
"""
from functools import lru_cache
import re

from .tactical_standard_pool import standard_combat_pool, standard_role_cards


LANDS = ('Plains', 'Island', 'Swamp', 'Mountain', 'Forest')
MANA = dict(zip('WUBRG', LANDS))
# (front-face card types, relevant Oracle clause). Extra effects are possible;
# the native solver must still resolve every strategic branch it admits.
_RULES = {
    'sweeper': (('Instant', 'Sorcery'), r'(?:destroy|exile) all creatures|damage to (?:each|all) creatures?\b|all creatures get -\d+/-\d+|each player sacrifices? a creature'),
    'public_sweeper': (('Artifact', 'Enchantment', 'Creature'), r'^[^\n]*:\s*[^\n]*(?:destroy all creatures|exile all creatures|damage to each creature)'),
    'impulse': (('Instant', 'Sorcery'), r'exile the top (?:card|two cards|three cards) of your library\.[^\n]*(?:(?:end of (?:your next |this )?turn|your next end step)[^\n]*(?:play|cast)|(?:play|cast)[^\n]*(?:end of (?:your next |this )?turn|your next end step))'),
    'draw': (('Instant', 'Sorcery'), r'(?:^|\. )(?:you |target player )?draws? (?:two|three|four) cards\b'),
    'life_draw': (('Instant', 'Sorcery'), r'(?:draws? .*cards?[^\n]* loses? .*life|loses? .*life[^\n]*draws? .*cards?|pay .*life[^\n]*\n?[^\n]*draw .*cards?)'),
    'disruption': (('Instant', 'Sorcery'), r'(?:reveals? their hand|look at (?:their|target opponent.s) hand)[^\n]*(?:discard|exile)'),
    'reanimate': (('Instant', 'Sorcery'), r'return (?:up to one |another )?target creature card (?:with [^.]*? )?from (?:your|a) graveyard to the battlefield'),
    'bounce': (('Instant',), r'return (?:up to one )?target (?:nonland permanent|creature)(?: [^.]*?)? to its owner.s hand'),
    'damage': (('Instant', 'Sorcery'), r'deals? [1-9][0-9]* damage to (?:any target|target creature)'),
    'removal': (('Instant', 'Sorcery'), r'(?:destroy|exile) (?:up to one )?target (?:nonland permanent|[^.\n]{0,25}creature)'),
    'landfall': (('Creature',), r'whenever a land (?:you control enters|enters (?:the battlefield )?under your control)'),
    'mana_creature': (('Creature',), r'\{t\}: add (?:\{[wubrg]\}|one mana of any color)'),
    'tapland': (('Land',), r'enters (?:the battlefield )?tapped'),
    'second_spell': (('Creature', 'Enchantment', 'Artifact'), r'(?:cast|casts) (?:your|their) second spell each turn'),
    'resilient': (('Creature',), r'when [^.\n]*?dies, [^\n]*(?:draw|create|return)'),
    'self_sacrifice': (('Creature',), r'sacrifice (?:this (?:artifact )?creature|this permanent|~):'),
    'anthem': (('Creature', 'Enchantment', 'Artifact'), r'(?:other )?(?:creatures|[a-z]+ creatures) you control(?: with [a-z ]+)? get \+[1-9]/\+[1-9]'),
    'modal': (('Instant', 'Sorcery'), r'choose (?:one|two|three|one or more)\b[^\n]*\n•'),
    'trick': (('Instant',), r'target creature[^\n]*(?:gets? \+|gains? (?:hexproof|indestructible|flying|first strike|double strike))|double target creature.s power'),
}


@lru_cache(maxsize=1)
def _by_name():
    return {card.name: card for card in standard_role_cards()}


def named_card(name):
    return _by_name()[name]


@lru_cache(maxsize=None)
def role_cards(key):
    types, pattern = _RULES[key]
    matcher = re.compile(pattern, re.MULTILINE)
    result = []
    for card in standard_role_cards():
        if not any(kind in card.type_line.split(' — ')[0].split() for kind in types):
            continue
        if 'Land' not in types and not card.ordinary_cost:
            continue
        text = re.sub(r'\([^()]*\)', '', card.oracle_text.lower().replace(card.name.lower(), '~')).strip()
        if matcher.search(text):
            result.append(card)
    return tuple(result)


@lru_cache(maxsize=None)
def creature_names(land=None, *, min_cost=0, max_cost=None, min_power=0, max_power=None,
                   min_toughness=1, max_toughness=None, require=(), exclude=(), closed=True):
    """Match printed bodies. Open roles allow other abilities to enter native search."""
    required, excluded = set(require), set(exclude)
    return tuple(c.name for c in standard_combat_pool() if (c.passive or not closed)
                 and (land is None or all(source == land for source in c.lands))
                 and min_cost <= c.mana_value and (max_cost is None or c.mana_value <= max_cost)
                 and min_power <= c.power and (max_power is None or c.power <= max_power)
                 and min_toughness <= c.toughness and (max_toughness is None or c.toughness <= max_toughness)
                 and required.issubset(c.combat_keywords) and excluded.isdisjoint(c.combat_keywords))


def mana_sources(cards, *, fallback):
    """Derive basic-land requirements from the selected roles."""
    colors = {land for name in cards for land in named_card(name).lands}
    return [land for land in LANDS if land in colors] or [fallback]


def choose_card(rng, role, *, color=None, min_cost=0, max_cost=None):
    from .tactical_setup import SetupRejected
    pool = [c for c in role_cards(role) if (color is None or all(land == color for land in c.lands))
            and c.mana_value >= min_cost and (max_cost is None or c.mana_value <= max_cost)]
    if not pool:
        raise SetupRejected(f'No matching {role} in the requested colors and cost range')
    return rng.choice(pool)
