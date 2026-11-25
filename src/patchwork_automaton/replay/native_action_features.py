"""Canonical action meanings before the legacy Hartford feature projection.

Responses remain the exact original legal responses. Only their model inputs
are normalized. Mapping status is audit metadata, not a train/live origin flag.
"""
from collections.abc import Mapping

from . import action_semantics as abilities
from . import choice_semantics as choices
from .card_vocabulary import normalize_runtime_counters


KEYS = tuple(sorted(set(abilities.semantic_keys()) | set(choices.semantic_keys())))
KEY_INDEX = {key: index for index, key in enumerate(KEYS)}
FLAGS = ('semantic_ability', 'semantic_mode', 'semantic_counter', 'semantic_known',
         'semantic_unknown', 'semantic_cost_unknown', 'semantic_cost_choice')
NUMBERS = tuple('mode_mana_' + name for name in choices.MANA_ORDER) + ('counter_available',) + tuple('cost_mana_' + name for name in choices.MANA_ORDER)


def manifest():
    return dict(abilities=abilities.manifest(), choices=choices.manifest(),
                keys=KEYS, flags=FLAGS, numbers=NUMBERS,
                contract='Exact categorical meaning and costs; unresolved ability text and slots are audit provenance only')


def card_id(value):
    if isinstance(value, Mapping):
        return value.get('card', value.get('id'))
    return value


def source_name(raw, action):
    identifier = card_id(action.get('card', action.get('source', action.get('object'))))
    obj = next((obj for obj in raw.get('objects', ()) if obj.get('id') == identifier), None)
    if not obj or any(obj.get(k) for k in ('hideInfo', 'faceDown', 'face_down')):
        return None
    value = obj.get('card', obj.get('name'))
    return value if isinstance(value, str) and value else None


def normalize(raw, action, local):
    action, local = dict(action), dict(local)
    if action.get('kind') in ('ChooseSpellCost','ChooseActivationCost'):
        cost=next((r.get('cost') for r in raw.get('cost_choices',[]) if r.get('index')==action.get('cost')),None)
        local.update(semantic_cost_choice=True,semantic_cost_unknown=cost is None)
        if cost is not None:
            local.update(zip(('cost_mana_'+name for name in choices.MANA_ORDER),[cost['generic'],*cost['colored']],strict=True))
    semantic = action.pop('_choice_semantics', None)
    ability = action.get('ability')
    if semantic is None and isinstance(ability, Mapping) and ability.get('namespace') == 'arena':
        semantic = abilities.arena_ability_semantics(ability, source_name(raw, action), action.get('kind'))
    if semantic is None:
        semantic = choices.runtime_mode_semantics(raw, action)
    if semantic is None:
        semantic = choices.runtime_counter_semantics(action)
        if semantic is not None and action.get('kind') == 'SelectTargetCounter':
            pending = raw.get('target_counter_removal') or {}
            target = pending.get('target')
            if target is not None:
                obj = next((obj for obj in raw.get('objects', ())
                            if obj.get('id') == card_id(target)), None)
                if obj is not None:
                    counters = normalize_runtime_counters(obj.get('counters'))
                    selected = normalize_runtime_counters(pending.get('selected'))
                    kind = semantic.get('counter')
                    amount = counters.get(kind, 0)
                    if amount is not None:
                        semantic['available_count'] = max(0, amount - (selected.get(kind) or 0))
                action = dict(kind='ChooseHandCard', object={'card': card_id(target)})
    if semantic is None:
        semantic = abilities.runtime_ability_semantics(raw, action)
    if semantic is None:
        allocation = choices.runtime_counter_quantities(action)
        if allocation is None:
            return action, local, (), None
        local.update(semantic_counter=True, semantic_known=bool(allocation), semantic_unknown=False)
        sparse = tuple((KEY_INDEX['counter:' + kind], float(amount))
                       for kind, amount in allocation.items() if 'counter:' + kind in KEY_INDEX)
        unknown = set(allocation) - {key.removeprefix('counter:') for key in KEY_INDEX if key.startswith('counter:')}
        local['semantic_unknown'] = bool(unknown)
        return action, local, sparse, dict(family='counter', status='unknown' if unknown else 'mapped', allocation=allocation)
    semantic = dict(semantic)
    key, family = semantic.get('key'), semantic['family']
    if family == 'ability' and semantic['status'] != 'verified':
        # Arena text has no common runtime category until the slot is verified.
        # A live slot ordinal is also engine-local. Keep both in the audit.
        key = None
    if key is not None and key not in KEY_INDEX:
        raise ValueError('Action semantic key is outside the frozen vocabulary')
    local.update({'semantic_' + family: True, 'semantic_known': key is not None,
                  'semantic_unknown': key is None})
    if family == 'ability':
        local['ability_unmapped'] = key is None
        if action.get('kind') in ('TapMana', 'TapGrantedMana', 'AnnounceMana', 'ActivateMana'):
            # Intrinsic mana uses a shortcut in live play; Arena offers the
            # explicit ability. Keep the actual legal response unchanged while
            # giving both forms the same actor features.
            action = dict(kind='AnnounceMana', card=action['card'],
                          ability=action.get('ability'),
                          counter_payment=action.get('counter_payment', {}),
                          production=action.get('production', [None] * 6))
            production = semantic.get('production')
            if production is not None:
                action['production'] = list(production)
            else:
                action.setdefault('production', [None] * 6)
        action['ability'] = None
        local.pop('ordinal', None)
    elif family == 'mode':
        if key is not None:
            action['mode'] = None
            local.pop('ordinal', None)
        cost = semantic.get('additional_mana')
        local['semantic_cost_unknown'] = cost is None
        if cost is not None:
            if len(cost) != len(choices.MANA_ORDER):
                raise ValueError('Invalid canonical mode cost')
            local.update(zip(NUMBERS[:len(cost)], cost, strict=True))
    elif family == 'counter':
        if key is not None:
            local.pop('ordinal', None)
        if semantic.get('available_count') is not None:
            local['counter_available'] = semantic['available_count']
    sparse = () if key is None else ((KEY_INDEX[key], 1.),)
    return action, local, sparse, semantic
