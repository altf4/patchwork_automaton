"""Discover targetless permanent spells with native entry or first-chapter removal."""
from dataclasses import dataclass
from functools import lru_cache
import re

from .tactical_standard_pool import StandardCard, standard_role_cards


AWAKEN = 'Awaken the Honored Dead'


@dataclass(frozen=True, slots=True)
class ETBRemovalRole:
    card: StandardCard
    kind: str
    effect: str
    target: str
    opponent_only: bool
    optional: bool  # "Up to one" permits choosing zero targets when the trigger goes on the stack.
    optional_effect: bool  # "You may" permits declining the effect when the trigger resolves.
    other: bool
    min_mana: int | None
    max_mana: int | None
    max_power: int | None
    max_toughness: int | None
    tapped: bool
    nontoken: bool
    excluded_subtype: str | None


_TARGETS = {
    'artifact, creature, or enchantment': 'artifact_creature_or_enchantment',
    'artifact or enchantment': 'artifact_or_enchantment',
    'artifact or creature': 'artifact_or_creature',
    'creature or planeswalker': 'creature_or_planeswalker',
    'artifact or land': 'artifact_or_land',
    'noncreature artifact': 'noncreature_artifact',
    'noncreature permanent': 'noncreature_permanent',
    'nonland permanent': 'nonland',
    'nonbasic land': 'nonbasic_land',
    'artifact': 'artifact',
    'creature': 'creature',
    'enchantment': 'enchantment',
    'permanent': 'permanent',
}
_REMOVAL = re.compile(
    r'(?P<each>for each opponent, )?(?P<may>you may )?(?P<effect>destroy|exile) '
    r'(?P<optional>up to one )?(?P<other>other )?target '
    r'(?P<tapped>tapped )?(?P<nontoken>nontoken )?(?:non-(?P<excluded>[a-z]+) )?'
    r'(?P<target>' + '|'.join(map(re.escape, _TARGETS)) + r')'
    r"(?P<controller> an opponent controls| you don['’]t control| that player controls)?"
    r'(?: with (?P<stat>mana value|power|toughness) (?P<value>\d+) or (?P<bound>less|greater))?'
    r'(?: until [^,.]+ leaves the battlefield)?\.'
)
_ETB = re.compile(r'^(?:[^,.—]+ — )?when (?P<source>[^,]+) enters(?: the battlefield)?, (?P<body>.+)$')
_CHAPTER = re.compile(r'^i(?:, ii(?:, iii)?)? — (?:[^,.—]+ — )?(?P<body>.+)$')


def _role(card):
    types, _, subtypes = card.type_line.lower().partition(' — ')
    if not card.ordinary_cost or not {'artifact', 'creature', 'enchantment', 'planeswalker'} & set(types.split()):
        return None
    # Auras target as spells. This exercise asks whether to spend a targetless permanent.
    if 'aura' in subtypes.split() or 'land' in types.split():
        return None
    name = card.faces[0].name.lower()
    subjects = {name, name.split(',')[0]}
    for kind in (*types.split(), *subtypes.split()):
        subjects.add('this ' + kind)
    for line in re.sub(r'\([^()]*\)', '', card.oracle_text.lower()).splitlines():
        line = line.strip()
        trigger = _ETB.fullmatch(line)
        if trigger and trigger['source'] in subjects:
            kind = 'etb'
        else:
            trigger = _CHAPTER.fullmatch(line) if 'saga' in subtypes.split() else None
            if not trigger:
                continue
            kind = 'chapter'
        body = trigger['body'].removeprefix('if you cast it, ')
        match = _REMOVAL.match(body)
        if not match:
            continue
        # Exiling and immediately returning an object is a blink, not a removal.
        if 'return' in body[match.end():] and 'to the battlefield' in body[match.end():]:
            continue
        if match['controller'] == ' that player controls' and not match['each']:
            continue
        stat, bound = match['stat'], match['bound']
        if stat in ('power', 'toughness') and bound == 'greater':
            continue
        n = int(match['value']) if stat else None
        return ETBRemovalRole(
            card=card, kind=kind, effect=match['effect'], target=_TARGETS[match['target']],
            opponent_only=bool(match['controller']), optional=bool(match['optional']),
            optional_effect=bool(match['may']), other=bool(match['other']),
            min_mana=n if (stat, bound) == ('mana value', 'greater') else None,
            max_mana=n if (stat, bound) == ('mana value', 'less') else None,
            max_power=n if stat == 'power' else None, max_toughness=n if stat == 'toughness' else None,
            tapped=bool(match['tapped']), nontoken=bool(match['nontoken']), excluded_subtype=match['excluded'])
    return None


@lru_cache(maxsize=1)
def _roles():
    return tuple(role for card in standard_role_cards() if (role := _role(card)) is not None)


def etb_removal_roles(runtime=None):
    """Propose destroy/exile roles from the pinned inventory. Native branches validate actual targets and outcomes."""
    if runtime is not None:
        standard_role_cards(runtime)
    return _roles()
