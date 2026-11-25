"""Pinned, verified meanings for printed activated abilities across engines.

Arena group IDs and RustMage slots are lookup keys in separate namespaces.
Only rows verified against the pinned typed definition acquire a shared key.
Granted/borrowed abilities and unknown catalogue entries remain explicit unknowns.
"""
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
import re
import unicodedata


def normalize_ability_text(text, card_name=None):
    """Conservative display normalization, never a fuzzy rules-text match."""
    if not isinstance(text, str):
        return ''
    text = unicodedata.normalize('NFKC', text)
    text = text.translate(str.maketrans({'’': "'", '‘': "'", '−': '-', '–': '-', '—': '-'}))
    text = re.sub(r'<[^>]*>', '', text)
    # Arena uses one display group for several consecutive mana symbols.
    def mana(match):
        body = match.group(1)
        if body.startswith('o'):
            symbols = body.split('o')[1:]
            if symbols and all(re.fullmatch(r'[0-9WUBRGCTXQSP/]+', s, re.I) for s in symbols):
                return ''.join('{' + s.upper() + '}' for s in symbols)
        return '{' + body.upper() + '}'
    text = re.sub(r'\{([^{}]+)\}', mana, text)
    # Basic land abilities can be entirely enclosed in reminder parentheses.
    if re.fullmatch(r'\(\{[^{}]+\}: Add .*\)', text.strip(), re.I):
        text = text.strip()[1:-1]
    if card_name:
        text = re.sub(re.escape(card_name), '~', text, flags=re.I)
        if ',' in card_name:
            text = re.sub(r'\b' + re.escape(card_name.split(',', 1)[0]) + r'\b', '~', text, flags=re.I)
    text = re.sub(r'\bCARDNAME\b', '~', text, flags=re.I)
    text = re.sub(r'\bthis (?:artifact|creature|enchantment|equipment|land|planeswalker|token|case|class)\b',
                  '~', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip().lower()


def semantic_key(text, card_name=None):
    normalized = normalize_ability_text(text, card_name)
    return 'ability:' + hashlib.sha256(normalized.encode()).hexdigest() if normalized else None


@lru_cache(maxsize=1)
def ability_metadata():
    blob = files('patchwork_automaton').joinpath('data/arena-activation-semantics.json.gz').read_bytes()
    data = json.loads(gzip.decompress(blob))
    data['sha256'] = hashlib.sha256(blob).hexdigest()
    return data


@lru_cache(maxsize=1)
def _indices():
    live, arena = {}, {}
    for row in ability_metadata()['abilities']:
        for kind in row['action_kinds']:
            key = (row['card'], row['slot'], kind)
            if key in live:
                raise ValueError('Ambiguous verified engine ability')
            live[key] = row['key']
        for name in [row['card'],*row.get('arena_card_aliases',())]:
            for group in row['arena_groups']:
                for kind in row['action_kinds']:
                    key = (name, group, kind)
                    if key in arena and arena[key] != row['key']:
                        raise ValueError('Ambiguous verified Arena ability')
                    arena[key] = row['key']
    return live, arena


@lru_cache(maxsize=1)
def semantic_keys():
    from .card_vocabulary import metadata
    return tuple(sorted({semantic_key(text) for text in metadata()['abilities'].values() if text}
                        | {row['key'] for row in ability_metadata()['abilities']}))


ability_vocabulary = semantic_keys

_BASIC_TYPES=('Plains','Island','Swamp','Mountain','Forest')
_MANA_GROUPS={1001:0,1002:1,1003:2,1004:3,1005:4,1152:5}


def _intrinsic_result(color):
    production=tuple(int(i==color) for i in range(6))
    return dict(key=semantic_key('{T}: Add {'+'WUBRGC'[color]+'}.'),
        status='verified',family='ability',production=production)


@lru_cache(maxsize=1)
def _fixed_productions():
    result={}
    for row in ability_metadata()['abilities']:
        value=row.get('fixed_production')
        if value is not None:result[row['key']]=tuple(value)
    return result


def _result(key,status):
    return dict(key=key,status=status,family='ability',production=_fixed_productions().get(key))


def _tap_mana_color(obj, desired=None):
    """Mirror only the fully observed, no-removal intrinsic branch of schema213.

    Ability-removal evaluation contains ordered grant provenance not exposed in
    ObjectView. Such cases remain unknown, even when printed types seem obvious.
    """
    if not obj or 'abilities' not in obj or obj['abilities'] is not None:return None
    kinds=obj.get('kinds');subtypes=obj.get('granted_subtypes')
    if type(kinds) is not int or not isinstance(subtypes,dict):return None
    known_fields={'suppress_printed','land_only','all_creature_types','chosen','added','creature_types',
        'additional_creature_types','effective_basic_lands','suppress_printed_land','suppress_printed_artifact',
        'added_basic_lands','basic_land','card_types'}
    if set(subtypes)-known_fields:return None
    recipe=ability_metadata()['intrinsic_sources'].get(obj.get('card'))
    if recipe is None:return None
    fallback=recipe['mana_color']
    if not recipe['kind']&2 and type(fallback) is int:return fallback if desired is None or desired==fallback else None
    if kinds&2:
        if 'card_types' in subtypes and (type(subtypes['card_types']) is not int or not subtypes['card_types']&2):return None
        if 'effective_basic_lands' in subtypes:
            current=subtypes['effective_basic_lands']
            if not isinstance(current,list) or any(t not in _BASIC_TYPES for t in current):return None
            current=set(current)
        else:
            added=subtypes.get('added_basic_lands',[])
            basic=subtypes.get('basic_land')
            if not isinstance(added,list) or any(t not in _BASIC_TYPES for t in added):return None
            if basic is not None and basic not in _BASIC_TYPES:return None
            current=set(added)
            if basic:current.add(basic)
            if not basic and not subtypes.get('suppress_printed_land') and not subtypes.get('suppress_printed'):
                current.update(recipe['basic_types'])
        for color,subtype in enumerate(_BASIC_TYPES):
            if subtype in current and (desired is None or desired==color):return color
    if recipe['kind']&2 and recipe['basic_types']:return None
    return fallback if type(fallback) is int and (desired is None or desired==fallback) else None


def arena_ability_semantics(ability_dict, source_name=None, action_kind=None):
    from .card_vocabulary import metadata
    if not isinstance(ability_dict, dict):
        return _result(None,'unmapped')
    group = ability_dict.get('group_id')
    if action_kind in ('TapMana','AnnounceMana','ActivateMana') and type(group) is int and group in _MANA_GROUPS:
        return _intrinsic_result(_MANA_GROUPS[group])
    key = _indices()[1].get((source_name, group, action_kind))
    if key:
        return _result(key,'verified')
    # Keep a known source text even when the corresponding runtime ability is
    # not verified. Its status prevents claiming this is engine alignment.
    text = metadata()['abilities'].get(str(group))
    if text:
        return _result(semantic_key(text),'text_only')
    return _result(None,'unmapped')


def runtime_ability_semantics(raw, action):
    if action.get('kind')=='TapGrantedMana':
        source=action.get('card');grantor=action.get('grantor') or {}
        production=action.get('production',[])
        if grantor.get('card')!=source or len(production)!=6 or sum(production)!=1 or any(v not in (0,1) for v in production):return None
        color=production.index(1)
        obj=next((o for o in raw.get('objects',()) if o.get('id')==source),None)
        if _tap_mana_color(obj,desired=color)!=color:return None
        return _intrinsic_result(color)
    if action.get('kind') not in ('AnnounceActivate','Activate','AnnounceMana','ActivateMana','TapMana'):
        return None
    source = action.get('card')
    obj = next((o for o in raw.get('objects',()) if o.get('id')==source),None)
    name = None if not obj or obj.get('face_down') or obj.get('faceDown') or obj.get('hideInfo') else obj.get('card',obj.get('name'))
    ability = action.get('ability')
    if name is not None and action['kind']=='TapMana':
        color=_tap_mana_color(obj)
        return _intrinsic_result(color) if color is not None else _result(None,'unmapped')
    if name is not None and action['kind'] in ('AnnounceMana','ActivateMana') and type(ability) is int and 65529<=ability<=65534:
        result=_intrinsic_result(65534-ability)
        if 'production' in action and action['production']!=list(result['production']) and action['production']!=result['production']:
            return _result(None,'unmapped')
        return result
    key = _indices()[0].get((name,ability,action['kind'])) if type(ability) is int else None
    return _result(key,'verified' if key else 'unmapped')


def manifest():
    data=ability_metadata()
    return dict(metadata_sha256=data['sha256'],runtime_pin=data['runtime_revision'],
        contract=data['contract'],counts=data['counts'],
        intrinsic_policy='Action-bound reserved slots; TapMana uses pinned recipe and current subtype overlay only with abilities=None',
        production_policy='Exact fixed base production only; variable mana choices and ambiguous intrinsic states remain unknown',
        arena_text_policy='Known pinned text retained with text_only status when no verified runtime correspondence exists')


def activated_ability_semantics(action, source_name):
    """Return a shared key only for an independently verified direct activation.

    The source name must be the acting player's visible source-card identity.
    Call this on the original runtime action, before schema projections discard
    the distinction between printed and granted/inherited activation kinds.
    """
    if action.get('kind') not in ('AnnounceActivate', 'Activate', 'AnnounceMana', 'ActivateMana'):
        return dict(key=None, status='not_applicable', family='ability')
    ability = action.get('ability')
    live, arena = _indices()
    if isinstance(ability, dict) and ability.get('namespace') == 'arena':
        return arena_ability_semantics(ability,source_name,action['kind'])
    elif type(ability) is int:
        key = live.get((source_name, ability, action['kind']))
    else:
        key = None
    return _result(key,'verified' if key else 'unmapped')
