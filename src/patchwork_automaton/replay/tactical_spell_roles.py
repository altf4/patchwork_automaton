"""Oracle-based role queries for short native spell and trigger exercises."""
from functools import lru_cache
import re

from .tactical_standard_pool import standard_combat_pool, standard_role_cards

_PUMP = re.compile(r'^target (?:attacking )?creature(?: you control)? gets \+(\d+)/\+(\d+) [^.]*until end of turn\.(?: untap it\.)?$')
_BURN = re.compile(r'^~ deals (\d+) damage to any target(?: and you gain \d+ life)?\.$')
_TARGET = r'(?:creature|nonland permanent)(?:, enchantment, or planeswalker| or planeswalker)?'
_EFFECTS = {
    'combat_pump': ('Instant', r'(?:^|\n)(?:target (?:attacking )?creature(?: you control)? gets \+[1-9]\d*/[+-]\d+|double target creature.s power)'),
    'combat_burn': ('Instant', r'(?:^|\n)~ deals [1-9]\d* damage to (?:any target|target (?:attacking or blocking )?creature)'),
    'destroy': ('Instant', r'(?:^|\n)destroy target ' + _TARGET + r'\.'),
    'exile': ('Instant', r'(?:^|\n)exile target ' + _TARGET + r'\.'),
    'compensated_removal': ('Instant', r'(?:^|\n)(?:destroy|exile) target ' + _TARGET + r'\. its controller creates'),
    'targeted_exile': ('Instant|Sorcery', r'(?:^|\n)exile target ' + _TARGET + r'\.'),
    'destroy_all': ('Instant|Sorcery', r'(?:^|\n)destroy all creatures\.'),
    'damage_all': ('Instant|Sorcery', r'(?:^|\n)~ deals \d+ damage to each creature\.'),
    'counter': ('Instant', r'^counter target (?:noncreature )?spell\.'),
    'protect': ('Instant', r'(?:^|\n)(?:target creature|put a \+1/\+1 counter on target creature)[^\n]*(?:indestructible|hexproof)[^\n]*until end of turn'),
    'tap_creature': ('Creature', r'(?:^|\n)(?:\{(?:\d+|[wubrg])\})*,? ?\{t\}: tap target creature(?: an opponent controls)?\.'),
    'attack_scaler': ('Creature', r'whenever [^\n]* attacks?, [^\n]* gets \+x/\+x until end of turn, where x is [^\n]*power'),
    'attack_partner': ('Creature', r'whenever [^\n]* attack(?:s)?, (?:[^\n]*target [^\n]*creature[^\n]* gets \+\d+/\+\d+[^\n]*until end of turn|draw a card if [^\n]*power|[^\n]*total power[^\n]*draw a card)'),
}


def _text(card):
    text = card.oracle_text.lower().replace(card.name.lower(), '~')
    return '\n'.join(line.strip() for line in re.sub(r'\([^()]*\)', '', text).splitlines() if line.strip())


def pump_amount(card):
    return int(_PUMP.fullmatch(_text(card))[1])


def burn_amount(card):
    return int(_BURN.fullmatch(_text(card))[1])


def _ordinary_x(card, text):
    if not re.fullmatch(r'(?:\{(?:X|[0-9]+|[WUBRG])\})+', card.mana_cost) or '{X}' not in card.mana_cost:
        return False
    # The closed mana proof requires a printed, fixed colored component and
    # no cost modifiers. Propose life or creature-material effects that the
    # objective can actually distinguish. RustMage grades targets and effects.
    if re.search(r'costs? (?:\{|less|more)|additional cost|kicker|bargain|convoke|affinity|improvise|choose one', text):
        return False
    return bool(re.search(r'deals x damage|loses x life|gets -x/-x|(?:destroy|exile) [^\n]*mana value x or less|each creature with mana value x or less loses all abilities', text))


@lru_cache(maxsize=None)
def spell_candidates(role):
    result = []
    for card in standard_role_cards():
        if card.layout != 'normal':
            continue
        types = card.type_line.split(' — ')[0].split()
        text = _text(card)
        if role == 'x_spell':
            match = ('Sorcery' in types or 'Instant' in types) and _ordinary_x(card, text)
        elif not card.ordinary_cost:
            match = False
        elif role == 'pump':
            match = 'Instant' in types and bool(_PUMP.fullmatch(text)) and pump_amount(card) > 0
        elif role == 'burn_any':
            match = 'Instant' in types and bool(_BURN.fullmatch(text))
        else:
            kinds, pattern = _EFFECTS[role]
            match = any(k in types for k in kinds.split('|')) and re.search(pattern, text)
        if match:
            result.append(card)
    return tuple(result)


@lru_cache(maxsize=None)
def spell_bodies(*, min_power=1, max_power=8, max_toughness=12, max_cost=6, single_hit=False):
    """Sample closed-combat creatures capable of attacking within the setup."""
    excluded = {'defender'}
    if single_hit:
        excluded.update(('double strike', 'lifelink', 'menace', 'hexproof', 'ward', 'indestructible'))
    return tuple(c for c in standard_combat_pool() if c.passive and min_power <= c.power <= max_power
                 and 1 <= c.toughness <= max_toughness and c.mana_value <= max_cost
                 and not (excluded & {k.lower().replace('_', ' ') for k in c.combat_keywords})
                 and (not single_hit or _simple_body(c)))


def _simple_body(card):
    # Exact one-point challenge pairs need unchanged combat power before the
    # final attack. Cycling, flash and ordinary combat keywords are inert in
    # this setup. Counter-, trigger- and conditional-stat creatures are used
    # in the broader unpaired pool.
    text = _text(card)
    if card.combat_profile == 'intrinsic':
        return True
    # Casting this spell and abilities usable only from hand have finished.
    # A trigger on the pending pump or on the resolution of damage is material.
    return card.combat_profile == 'casting or hand ability' and not re.search(
        r'whenever|when (?!you cast this spell)|enchant|counter on|additional attack', text)
