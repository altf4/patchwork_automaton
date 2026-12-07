"""Conservative, public-state rules for completed voluntary spell casts.

Rules describe the choice at commitment. They do not require the spell to
resolve: an opponent countering a bad cast does not undo the choice.
"""
from functools import lru_cache
import re

from .tactical_standard_pool import standard_role_cards


AWAKEN = 'Awaken the Honored Dead'
CREATURE, LAND = 1, 2  # Direct snapshot kind bits.
_COLOR = r'(?:white|blue|black|red|green)'
_OBJ = r'(?:creature|artifact|enchantment|planeswalker|vehicle|spacecraft|nonland permanent|permanent)'
_RESTRICTION = (rf'(?:(?:attacking or blocking|attacking|blocking|tapped|untapped|non-?[a-z]+|'
                rf'{_COLOR}(?: or {_COLOR})?) )?')
_SUFFIX = (r'(?: with (?:(?:power or toughness|mana value|power|toughness) [0-9]+(?: or (?:less|greater))?'
           r'|flying)| an opponent controls)?')
_REMOVE = re.compile(rf'(?:destroy|exile) target {_RESTRICTION}{_OBJ}(?:, {_OBJ},)?(?: or {_OBJ})?{_SUFFIX}\.'
                     r"(?: it can't be regenerated\.)?")
_SHRINK = re.compile(r'target creature gets -(\d+)/-(\d+) until end of turn\.')
_SWEEP = re.compile(r"(?:(?:this spell|~) can't be countered\. )?(?:(?:destroy|exile) all creatures"
                    r'|~ deals [1-9]\d* damage to each creature|all creatures get -[1-9]\d*/-[1-9]\d* until end of turn)\.'
                    r"(?: they can't be regenerated\.)?")
_COUNTER = re.compile(r'counter target (?:(?:artifact|enchantment|creature|noncreature|instant|sorcery'
                      r'|red|green|white|blue|black)(?: or (?:artifact|enchantment|creature|instant|sorcery'
                      r'|red|green|white|blue|black))? )?spell(?: with mana value \d+(?: or (?:greater|less))?)?\.')
_PUMP = re.compile(r'target (?:attacking |blocking )?creature gets \+(\d+)/\+(\d+)'
                   r'(?: and gains (?:first strike|double strike|trample|flying|reach|indestructible|lifelink|vigilance))?'
                   r' until end of turn\.')
_BURN = re.compile(r'~ deals ([1-9]\d*) damage to any target\.')
_CONDITION = re.compile(r'\b(?:whenever|when|if|as long as) ([^,.\n]+)')
_NEGATIVE_BODY = re.compile(r'you (?:lose|discard|sacrifice|skip)|(?:can.t|cannot) (?:win|cast|gain|draw)'
                            r'|unless you|each opponent (?:draws|creates|gains)|return it to|transform|disturb'
                            r'|afterlife|soulshift|enduring|earthbend')
_KEYWORDS = re.compile(r'(?:(?:flying|vigilance|reach|trample|haste|deathtouch|defender|lifelink'
                       r'|first strike|double strike|flash|menace)(?:, |\n|$))+')
_MANA = re.compile(r'\{t\}: add \{[wubrgc]\}\.')
_SELECT = re.compile(r'(?:kicker (?:\{[0-9wubrg]+\})+ )?look at the top (?:[a-z]+|\d+) cards of your library'
                     r'(?:, where x is the number of lands you control)?\. put one of (?:them|those cards) into your hand\. '
                     r'(?:if this spell was kicked, put two of those cards into your hand instead\. )?'
                     r'put the rest on the bottom of your library in (?:a random|any) order\.')


@lru_cache(maxsize=1)
def _catalogue():
    return {card.name: card for card in standard_role_cards()}


@lru_cache(maxsize=None)
def _text(name):
    card = _catalogue().get(name)
    # Alternate faces and transformed objects need a face-specific binding.
    if card is None or card.layout != 'normal':
        return None
    return re.sub(r'\([^()]*\)', '', card.oracle_text.lower()).replace(name.lower(), '~').replace('’', "'").strip()


@lru_cache(maxsize=None)
def _source_rule(name):
    text = _text(name)
    card = _catalogue().get(name)
    if not text or not {'Instant', 'Sorcery'}.intersection(card.type_line.split(' — ')[0].split()):
        return None
    # Cycling is an ability used from hand. The caller observed an actual
    # normal spell, not this alternative action.
    text = re.sub(r'\ncycling (?:\{[0-9wubrg]+\})+$', '', text).replace('\n', ' ')
    # Match the entire spell. "Destroy target creature. Its controller
    # creates ..." and blink, modal, cantrip, and additional-cost spells abstain.
    for kind, pattern in (('sweep', _SWEEP), ('remove', _REMOVE), ('shrink', _SHRINK),
                          ('counter', _COUNTER), ('pump', _PUMP), ('burn', _BURN)):
        match = pattern.fullmatch(text)
        if match and (kind != 'pump' or any(map(int, match.groups()))):
            return kind, tuple(map(int, match.groups()))
    return None


@lru_cache(maxsize=None)
def _possible_payoffs(name):
    card = _catalogue().get(name)
    if card is None:
        return None
    # Triggers on either face of a transforming permanent can veto a label.
    text = '\n'.join(re.sub(r'\([^()]*\)', '', f.oracle_text.lower()) for f in card.faces)
    flags = set()
    for condition in _CONDITION.findall(text):
        if re.search(r'\bcast(?:s)?\b', condition) and re.search(r'spell|instant|sorcery', condition):
            if re.search(r'\byou(?: have)? cast', condition):
                flags.add('own_cast')
            elif re.search(r'opponents? casts?', condition):
                flags.add('opposing_cast')
            else:
                flags.add('cast')
        if re.search(r'\bdies?\b|leaves? the battlefield|sacrific|graveyard|exil', condition):
            flags.add('death')
        if 'target' in condition:
            flags.add('target')
        if re.search(r'damage|loses? life|lost life|life total', condition):
            flags.add('damage')
        if re.search(r'cards? (?:from|into|in) (?:a |your |their |an opponent.s )?(?:hand|library)', condition):
            flags.add('library')
    if re.search(r'\b(?:prowess|magecraft|storm|delirium)\b', text):
        flags.add('own_cast')
    if re.search(r'\b(?:valiant|heroic)\b', text):
        flags.add('target')
    if re.search(r'\b(?:undying|persist|morbid|descend)\b', text):
        flags.add('death')
    if re.search(r'\b(?:enrage|bloodthirst|redirect|prevent)\b|damage[^.\n]*(?:instead|lifelink)', text):
        flags.add('damage')
    if re.search(r'\b(?:instant|sorcery|noncreature) spells?[^.\n]*(?:lifelink|copy|copies)', text):
        flags.add('own_cast')
    return flags


def _field_payoff(obj, events, seat):
    flags = _possible_payoffs(obj.get('name'))
    if flags is None:
        # The Empower Jace factory produces a token with two loyalty abilities
        # (surveil and draw) and no triggered or static ability.
        return (obj.get('token') or {}).get('factory_identity') != '@token/jace-planeswalker'
    return bool(flags & events or ('own_cast' if obj['controller'] == seat else 'opposing_cast') in flags)


def _ordinary(item, seat):
    cast = item.get('cast') or {}
    return (item.get('kind') == 'Spell' and not item.get('is_copy') and not item.get('copy_event')
            and item.get('mode') is None and cast.get('caster', seat) == seat
            and cast.get('face', 'Normal') == 'Normal' and cast.get('method', 'Normal') == 'Normal'
            and cast.get('origin', 'Hand') == 'Hand')


def supported_cast(item):
    """Whether the registered rules recognize this ordinary physical spell."""
    seat = item.get('controller')
    name = (item.get('source') or {}).get('card')
    return seat in ('P0', 'P1') and _ordinary(item, seat) and (name == AWAKEN or _source_rule(name) is not None)


def _safe_counter_target(raw, item, target, seat, field):
    # Countering one's own sweeper, harmful trigger-bearing permanent, or
    # redirected spell can save the game. Certify only an otherwise benign spell.
    others = [s for s in raw['stack'] if s['id'] != item['id']]
    if len(others) != 1:
        return False
    spell = others[0]
    src = spell.get('source') or {}
    if (not _ordinary(spell, seat) or spell.get('controller') != seat
            or target not in ({'Spell': src.get('id')}, {'Stack': spell['id']})):
        return False
    name = src.get('card')
    text = _text(name)
    if text is None:
        return False
    if 'Creature' in _catalogue()[name].type_line and (not text or _KEYWORDS.fullmatch(text) or _MANA.fullmatch(text)):
        return True
    if _SELECT.fullmatch(' '.join(text.split())):
        return True
    opposing = 'P1' if seat == 'P0' else 'P0'
    rule = _source_rule(name)
    if rule is None or len(spell.get('targets', ())) != 1:
        return False
    original_target = spell['targets'][0].get('target')
    if rule[0] == 'burn' and original_target == {'Player': opposing}:
        return True
    for obj in field:
        if original_target == {'Card': obj.get('id')} and obj['kinds'] & CREATURE:
            return ((rule[0] == 'pump' and obj['controller'] == seat)
                    or (rule[0] == 'remove' and obj['controller'] == opposing))
    return False


def classify_commit(raw, item, cast_raw_summary):
    """Return one witnessed mistake or None. The caller binds voluntary casts.

    source, controller, target and kind bits are read from the public Direct
    snapshot. Any uncertain board payoff, unsupported effect, or target change
    abstains. Activated abilities and copies have no voluntary cast to attribute.
    """
    seat = item.get('controller')
    if seat not in ('P0', 'P1') or not isinstance(cast_raw_summary, dict):
        return None
    source = item.get('source') or {}
    name = source.get('card')
    awaken = (name == AWAKEN and item.get('kind') == {'TriggeredAbility': {'ability': 0}}
              and not item.get('is_copy') and not item.get('copy_event'))
    if not awaken and not _ordinary(item, seat):
        return None
    rule = None if awaken else _source_rule(name)
    if not awaken and rule is None:
        return None
    if (raw.get('retarget') or raw.get('temporary_controls') or raw.get('delayed_returns')
            or raw.get('delayed_sacrifices') or raw.get('death_exile_replacements') or raw.get('replacement_choice')):
        return None
    if 'objects' not in raw or 'stack' not in raw:
        return None
    field = [o for o in raw['objects'] if o.get('zone') == 'Battlefield']
    if any(not isinstance(o.get('kinds'), int) or o.get('controller') not in ('P0', 'P1') for o in field):
        return None
    kind = 'entry' if awaken else rule[0]
    events = {'cast'}
    if kind != 'sweep':
        events.add('target')
    if kind in ('entry', 'remove', 'shrink', 'burn') or (kind == 'sweep' and any(o['kinds'] & CREATURE for o in field)):
        events.add('death')
    if kind == 'burn' or (kind == 'sweep' and 'death' in events and 'damage' in _text(name)):
        events.add('damage')
    if kind == 'counter':
        events.add('library')
    if any(_field_payoff(o, events, seat) for o in field if not (awaken and o.get('id') == source.get('id'))):
        return None
    targets = item.get('targets', ())
    target = targets[0].get('target') if len(targets) == 1 else None
    empty_stack = cast_raw_summary.get('clear_stack') is True
    if awaken:
        nonlands = [o for o in field if not o['kinds'] & LAND]
        if (empty_stack and cast_raw_summary.get('only_lands') is True and len(nonlands) == 1
                and nonlands[0].get('name') == AWAKEN and nonlands[0].get('controller') == seat
                and nonlands[0].get('id') == source.get('id') and target == {'Card': source['id']}):
            return dict(kind='self_destroying_entry', target=target,
                        reason='On a lands-only board, the mandatory first chapter targets the Saga itself.')
        return None
    kind, amounts = rule
    if kind == 'counter':
        if target and not empty_stack and _safe_counter_target(raw, item, target, seat, field):
            return dict(kind='counter_own_spell', target=target, reason='The only spell below the counter is the caster’s own beneficial spell.')
        return None
    if not empty_stack:
        return None
    if kind == 'sweep':
        if (not targets and cast_raw_summary.get('opponent_creatures') == 0
                and not any(o['controller'] != seat and o['kinds'] & CREATURE for o in field)
                and not any(_NEGATIVE_BODY.search(_text(o.get('name')) or '') for o in field if o['kinds'] & CREATURE)):
            return dict(kind='empty_creature_sweeper', reason='A creature-only sweeper was cast with no opposing creature on the battlefield.')
        return None
    if not isinstance(target, dict):
        return None
    if kind == 'burn' and target == {'Player': seat} and not item.get('source_keywords'):
        return dict(kind='burn_self', target=target, reason='A pure direct-damage spell targets its own caster.')
    creature = next((o for o in field if target == {'Card': o.get('id')} and o['kinds'] & CREATURE), None)
    if creature is None or creature.get('owner') != creature['controller'] or creature.get('attached_to') is not None:
        return None
    if any(o.get('attached_to') is not None and o['attached_to'] in (creature.get('id'), creature.get('reference'))
           for o in field):
        return None
    if targets[0].get('object') is not None and targets[0]['object'] != creature.get('reference'):
        return None
    if _NEGATIVE_BODY.search(_text(creature.get('name')) or ''):
        return None
    if kind == 'pump' and creature['controller'] != seat:
        return dict(kind='pump_opposing_creature', target=target, reason='A pure positive pump spell targets the opponent’s creature.')
    if creature['controller'] == seat:
        if kind == 'remove':
            return dict(kind='remove_own_creature', target=target, reason='A pure destroy or exile spell targets the caster’s own creature.')
        if kind in ('shrink', 'burn') and isinstance(creature.get('toughness'), int):
            lethal = (amounts[-1] + creature.get('damage', 0) >= creature['toughness'])
            if lethal and not item.get('source_keywords'):
                return dict(kind='remove_own_creature', target=target, reason='A lethal damage or toughness-reduction spell targets the caster’s own creature.')
    return None
