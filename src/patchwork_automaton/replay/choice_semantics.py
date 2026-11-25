"""Source-backed modal text and named counter meanings shared across engines.

Legal list positions and Arena group IDs remain provenance, never semantic IDs.
Mode text comes from the pinned Arena catalogue or the live engine's own
``mode_choices`` view. Exact canonical-text matches share an input category;
paraphrased and composite engine modes remain explicit unknowns.
"""
from collections.abc import Mapping
from functools import lru_cache
import re

from .action_semantics import normalize_ability_text
from .card_vocabulary import COUNTERS, counter_name, metadata, normalize_runtime_counters


MANA_ORDER = ('generic', 'white', 'blue', 'black', 'red', 'green', 'colorless')
STATUSES = ('mapped', 'text_only', 'unknown')
_COLORS = {'Generic': 0, 'White': 1, 'Blue': 2, 'Black': 3, 'Red': 4, 'Green': 5, 'Colorless': 6}
_COLOR_ENUM = {1: 'White', 2: 'Blue', 3: 'Black', 4: 'Red', 5: 'Green', 7: 'Generic', 12: 'Colorless'}


def _mana_symbols(text):
    """Decode only fixed ordinary mana; hybrid, X and nonmana costs are unknown."""
    tokens = re.findall(r'\{([^{}]+)\}', text)
    if not tokens or re.sub(r'\{[^{}]+\}', '', text).strip():
        return None
    values = [0] * len(MANA_ORDER)
    for token in tokens:
        token = token.upper()
        if token.isdecimal():
            values[0] += int(token)
        elif token in 'WUBRGC' and len(token) == 1:
            values['WUBRGC'.index(token) + 1] += 1
        else:
            return None
    return tuple(values)


def _mode_text(text, source_name=None):
    text = normalize_ability_text(text, source_name)
    # A Spree mode's displayed cost is a separate feature, not part of its effect.
    cost = None
    match = re.fullmatch(r'\+\s*((?:\{[^{}]+\}\s*)+)\s*-\s*(.+)', text)
    if match:
        cost = _mana_symbols(match[1])
        text = match[2]
    return text, cost, bool(match)


@lru_cache(maxsize=1)
def mode_vocabulary():
    return tuple(sorted({'mode:' + text for value in metadata()['abilities'].values()
                         if (text := _mode_text(value)[0])}))


@lru_cache(maxsize=1)
def _known_modes():
    return frozenset(mode_vocabulary())


def counter_vocabulary():
    return tuple('counter:' + kind for kind in COUNTERS)


def semantic_keys():
    """Deterministic exact categorical vocabulary; no hash buckets or collisions."""
    return tuple(sorted((*mode_vocabulary(), *counter_vocabulary())))


def manifest():
    return dict(version='arena-choice-semantics-v1', metadata_sha256=metadata()['sha256'],
                mode_contract='Exact canonical text category plus existing visible source-card context; no slot-order mapping',
                counter_contract='Pinned Arena enum name equals canonical RustMage CounterKind',
                cost_order=MANA_ORDER, statuses=STATUSES,
                limitations='Arena text availability does not prove a matching runtime mode; paraphrased and composite modes remain unknown')


def arena_mode_mana(costs):
    """Return fixed mode mana as (generic, W, U, B, R, G, C), or unknown."""
    if not isinstance(costs, (list, tuple)):
        return None
    values = [0] * len(MANA_ORDER)
    for cost in costs:
        if not isinstance(cost, Mapping) or cost.get('type') not in (1, 'CostType_Mana', 'Mana'):
            return None
        mana = cost.get('manaCost')
        if not isinstance(mana, Mapping):
            return None
        colors, count = mana.get('color', []), mana.get('count', 0)
        if type(count) is not int or count < 0 or len(colors) != 1:
            return None
        color = colors[0]
        if type(color) is int:
            color = _COLOR_ENUM.get(color)
        elif isinstance(color, str):
            color = color.removeprefix('ManaColor_')
        if color not in _COLORS:
            return None
        values[_COLORS[color]] += count
    return tuple(values)


def runtime_mode_mana(value):
    if value is None:
        return (0,) * len(MANA_ORDER)
    if not isinstance(value, Mapping):
        return None
    colored, generic = value.get('colored'), value.get('generic')
    if (not isinstance(colored, (list, tuple)) or len(colored) != 6
            or any(type(n) is not int or n < 0 for n in colored)
            or type(generic) is not int or generic < 0):
        return None
    return (generic, *colored)


def _mode_result(text, source_name, *, status, mana, provenance):
    canonical, displayed_mana, has_cost = _mode_text(text, source_name)
    key = 'mode:' + canonical if canonical else None
    if key not in _known_modes():
        key = None
    if has_cost and (displayed_mana is None or (mana is not None and mana != displayed_mana)):
        mana = None
    return dict(family='mode', key=key, status=status if key else 'unknown',
                text=canonical or None, source_name=source_name,
                additional_mana=mana, additional_mana_known=mana is not None,
                provenance=provenance)


def arena_mode_semantics(group_id, source_name=None, *, mode_costs=None):
    """Identify an offered mode from its group, without using its selected label.

    ``text_only`` means the source text is available. It does not assert that a
    corresponding RustMage mode exists or that the two engines implement the
    same complete spell. The actor's existing source-card context is separate.
    """
    text = metadata()['abilities'].get(str(group_id)) if type(group_id) is int else None
    _, displayed_mana, has_cost = _mode_text(text, source_name)
    mana = (displayed_mana if has_cost else (0,) * len(MANA_ORDER)) if mode_costs is None else arena_mode_mana(mode_costs)
    return _mode_result(text, source_name, status='text_only', mana=mana,
                        provenance=dict(namespace='arena', group_id=group_id))


def announcing_source_name(raw):
    packet = raw.get('announcing')
    if not isinstance(packet, Mapping) or any(packet.get(k) for k in ('hideInfo', 'faceDown', 'face_down')):
        return None
    source = packet.get('source')
    name = source.get('card') if isinstance(source, Mapping) else packet.get('source_card')
    return name if isinstance(name, str) and name else None


def runtime_mode_semantics(raw, action):
    """Look up the live semantic slot in mode_choices, never its list position."""
    if action.get('kind') != 'ChooseMode':
        return None
    mode = action.get('mode')
    matches = [row for row in raw.get('mode_choices') or ()
               if isinstance(row, Mapping) and type(mode) is int and row.get('mode') == mode]
    if len(matches) != 1:
        return dict(family='mode', key=None, status='unknown', additional_mana=None,
                    additional_mana_known=False, provenance=dict(namespace='rustmage', mode=mode))
    row = matches[0]
    return _mode_result(row.get('text'), announcing_source_name(raw), status='mapped',
                        mana=runtime_mode_mana(row.get('additional_mana')),
                        provenance=dict(namespace='rustmage', mode=mode))


def _counter_result(kind, provenance):
    known = kind in COUNTERS
    return dict(family='counter', key='counter:' + kind if known else None,
                status='mapped' if known else 'unknown', counter=kind if known else None,
                provenance=provenance)


def arena_counter_semantics(counter_type):
    name = metadata()['counter_types'].get(str(counter_type)) if type(counter_type) is int else None
    if isinstance(counter_type, str):
        name = counter_type.removeprefix('CounterType_')
        if name not in metadata()['counter_types'].values():
            name = None
    kind = counter_name(name) if name else None
    return _counter_result(kind, dict(namespace='arena', counter_type=counter_type))


def runtime_counter_semantics(action):
    if action.get('kind') not in ('SelectTargetCounter', 'ChooseSourceCounterKind', 'ChooseCreatureCounterCost'):
        return None
    value = action.get('counter')
    kind = counter_name(value) if isinstance(value, str) else None
    return _counter_result(kind, dict(namespace='rustmage', counter_type=value))


def runtime_counter_quantities(action):
    """Preserve a complete runtime allocation; never collapse it to a finish flag."""
    if action.get('kind') != 'ChooseCounterRemoval':
        return None
    values = normalize_runtime_counters(action.get('counters'))
    if any(type(amount) is not int or amount < 0 for amount in values.values()):
        raise ValueError('Invalid counter allocation')
    return {kind: amount for kind, amount in sorted(values.items()) if amount}
