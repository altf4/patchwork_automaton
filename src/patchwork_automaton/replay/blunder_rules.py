"""Shared proof predicates over compiled RustMage card and ability definitions."""

from collections.abc import Mapping
from functools import lru_cache

from .blunder_catalogue import definition, object_definition, spell_definition, token_identity


CREATURE, LAND = 1, 2
_DRAW_MODIFIERS = {'CantDrawCards', 'SkipEmptyLibraryDraws', 'DoubleDraw', 'DoubleDrawExceptFirst',
                   'ConditionalDoubleDraw', 'AdditionalDrawWithAtMostOneCard'}
_GAME_HAZARDS = ('retarget', 'temporary_controls', 'delayed_returns', 'delayed_sacrifices',
                 'death_exile_replacements', 'replacement_choice', 'zone_replacement_choice')


def source_definition(item):
    source = item.get('source') or {}
    facts = source.get('facts') or {}
    return definition(token_identity(facts) or source.get('card'))


def _ability(item):
    if item.get('is_copy') or item.get('copy_event') or item.get('borrowed_slot') is not None:
        return None
    kind = item.get('kind')
    if not isinstance(kind, Mapping):
        return None
    for label, key in (('TriggeredAbility', 'triggered'), ('ActivatedAbility', 'activated')):
        slot = (kind.get(label) or {}).get('ability')
        if type(slot) is int:
            slots = (source_definition(item) or {}).get(key, ())
            return slots[slot] if 0 <= slot < len(slots) else None
    return None


def ability_program(item):
    return (_ability(item) or {}).get('program')


def item_program(item):
    if item.get('kind') != 'Spell':
        return ability_program(item)
    if item.get('is_copy') or item.get('copy_event'):
        return None
    spell = spell_definition((item.get('source') or {}).get('card')) or {}
    mode = item.get('mode')
    modes = spell.get('modes', ())
    branch = spell.get('plain') if mode is None else modes[mode] if type(mode) is int and 0 <= mode < len(modes) else None
    return (branch or {}).get('program')


@lru_cache(maxsize=None)
def _possible_payoffs(name):
    native = definition(name)
    if native is None:
        return None
    flags = {event for trigger in native['triggered'] for event in trigger['events']}
    if native['has_zone_replacement']:
        flags.add('death')
    if native['has_damage_replacement']:
        flags.add('damage')
    if _DRAW_MODIFIERS.intersection(native['statics']):
        flags.add('library')
    return frozenset(flags)


def _field_payoff(obj, events, seat):
    native = object_definition(obj)
    if (native is None or obj.get('acquired_triggers')
            or (obj.get('abilities') or {}).get('grants')):
        return True
    flags = _possible_payoffs(native.get('identity', native['name']))
    return (flags is None or bool(flags & events)
            or ('cast' in events and ('own_cast' if obj['controller'] == seat else 'opposing_cast') in flags))


def _harmful_body(obj):
    native = object_definition(obj)
    return native is None or native['has_negative_body']


def _ordinary(item, seat):
    cast = item.get('cast') or {}
    return (item.get('kind') == 'Spell' and not item.get('is_copy') and not item.get('copy_event')
            and item.get('mode') is None and cast.get('caster', seat) == seat
            and cast.get('face', 'Normal') == 'Normal' and cast.get('method', 'Normal') == 'Normal'
            and cast.get('origin', 'Hand') == 'Hand')


def pure_effect(name):
    native = spell_definition(name) or {}
    plain = native.get('plain') or {}
    program = plain.get('program', ())
    if len(program) == 1 and not native.get('has_additional_cost') and not program[0].get('unsupported'):
        return program[0]
    return None


@lru_cache(maxsize=None)
def _source_rule(name):
    from .blunder_effects import _profile

    effect = pure_effect(name)
    if effect and effect['op'] == 'Counter':
        return 'counter', ()
    profile = _profile(dict(kind='Spell', controller='P0', source={'card': name}))
    if profile is None:
        return None
    kind, program, _ = profile
    if kind == 'damage':
        return 'burn', (program[0]['amount'],)
    if kind == 'shrink':
        return 'shrink', (-program[0]['power'], -program[0]['toughness'])
    return {'removal': 'remove', 'sweeper': 'sweep'}.get(kind, kind), ()


def _benign_spell(spell):
    native = source_definition(spell)
    if native and native.get('is_simple_creature'):
        return True
    plain = (spell_definition((spell.get('source') or {}).get('card')) or {}).get('plain') or {}
    program = plain.get('program', ())
    return (bool(program) and not plain.get('target_zones')
            and all(step['op'] in ('IfKicked', 'Skip', 'SelectLibraryTo') for step in program)
            and any(step['op'] == 'SelectLibraryTo' for step in program)
            and all(step.get('to_hand') is True for step in program if step['op'] == 'SelectLibraryTo'))


def _safe_counter_target(raw, item, target, seat, field):
    others = [spell for spell in raw['stack'] if spell['id'] != item['id']]
    if len(others) != 1:
        return False
    spell = others[0]
    source = spell.get('source') or {}
    if (not _ordinary(spell, seat) or spell.get('controller') != seat
            or target not in ({'Spell': source.get('id')}, {'Stack': spell['id']})):
        return False
    if _benign_spell(spell):
        return True
    rule = _source_rule(source.get('card'))
    targets = spell.get('targets', ())
    if rule is None or len(targets) != 1:
        return False
    kind, _ = rule
    chosen = targets[0]['target']
    opposing = 'P1' if seat == 'P0' else 'P0'
    if kind == 'burn' and chosen == {'Player': opposing}:
        return True
    return any(chosen == {'Card': obj['id']} and obj['kinds'] & CREATURE
               and ((kind == 'pump' and obj['controller'] == seat)
                    or (kind == 'remove' and obj['controller'] == opposing)) for obj in field)


def _entry_destroy(trigger):
    targets = trigger['target_groups']
    return ((trigger['condition'] == 'SelfEnters' or trigger.get('chapter') == 1)
            and len(targets) == 1 and targets[0]['minimum'] == targets[0]['maximum'] == 1
            and len(trigger['program']) == 1 and trigger['program'][0]['op'] == 'Destroy')


@lru_cache(maxsize=None)
def has_destroying_entry(name):
    return any(_entry_destroy(trigger) for trigger in (definition(name) or {}).get('triggered', ()))


def supported_cast(item):
    seat = item.get('controller')
    name = (item.get('source') or {}).get('card')
    return seat in ('P0', 'P1') and _ordinary(item, seat) and (
        has_destroying_entry(name) or _source_rule(name) is not None
    )


def classify_commit(raw, item, cast):
    """Classify a bound cast or an entry trigger of that exact permanent."""
    from .blunder_effects import classify_spell_blunder

    seat = item.get('controller')
    if seat not in ('P0', 'P1') or any(raw.get(key) for key in _GAME_HAZARDS):
        return None
    field = [obj for obj in raw['objects'] if obj.get('zone') == 'Battlefield']
    source = item.get('source') or {}
    targets = item.get('targets', ())
    target = targets[0].get('target') if len(targets) == 1 else None
    if isinstance(item['kind'], Mapping):
        trigger = _ability(item)
        nonlands = [obj for obj in field if not obj['kinds'] & LAND]
        if (trigger and _entry_destroy(trigger) and cast.get('only_lands') and cast.get('clear_stack')
                and len(nonlands) == 1 and nonlands[0]['controller'] == seat
                and nonlands[0]['id'] == source.get('id') and target == {'Card': source['id']}
                and not any(_field_payoff(obj, {'death', 'target'}, seat) for obj in field if obj is not nonlands[0])):
            return dict(kind='self_destroying_entry', target=target,
                        reason='On a lands-only board, the mandatory entry effect targets its source.')
        return None
    counter = pure_effect(source.get('card'))
    if (counter and counter['op'] == 'Counter' and _ordinary(item, seat) and target and not cast.get('clear_stack')
            and not any(_field_payoff(obj, {'cast', 'target', 'library'}, seat) for obj in field)
            and _safe_counter_target(raw, item, target, seat, field)):
        return dict(kind='counter_own_spell', target=target,
                    reason='The only spell below the counter is the caster’s own beneficial spell.')
    return classify_spell_blunder(raw, item, cast)
