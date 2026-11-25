"""Causal, source-backed Arena state facts; no printed-state substitutions.

Arena group IDs and RustMage slot numbers deliberately have different namespaces.
Unknown catalogue entries remain identifiable without inventing engine slots.
"""
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
import re


def snake(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


@lru_cache(maxsize=1)
def metadata():
    blob = files('patchwork_automaton').joinpath('data/arena-state-metadata.json.gz').read_bytes()
    data = json.loads(gzip.decompress(blob))
    data['sha256'] = hashlib.sha256(blob).hexdigest()
    return data


def counter_name(name):
    return {'P1P1': 'plus_one', 'M1M1': 'minus_one'}.get(name, snake(name))


COUNTERS = tuple(sorted({counter_name(name) for key, name in metadata()['counter_types'].items()
                         if int(key) != 0}))
# Bits are the pinned RustMage Keywords contract, not Arena's group IDs.
KEYWORD_BITS = {'flying': 0, 'reach': 1, 'haste': 2, 'vigilance': 3, 'defender': 4,
                'flash': 5, 'lifelink': 6, 'deathtouch': 7, 'trample': 8,
                'first strike': 9, 'double strike': 10, "can't block": 11,
                'hexproof': 12, 'indestructible': 13, "can't be blocked": 14,
                'menace': 15, 'changeling': 19, 'skulk': 20, 'split second': 31,
                'decayed': 37, 'wither': 45, 'riot': 48, 'rebound': 49}


@lru_cache(maxsize=1)
def keyword_groups():
    return {int(identifier): KEYWORD_BITS[text.lower().strip()]
            for identifier, text in metadata()['abilities'].items()
            if text.lower().strip() in KEYWORD_BITS}


def detail(annotation, key):
    for item in annotation.get('details', ()):
        if item.get('key') == key:
            for field in ('valueInt32', 'valueUint32', 'valueString'):
                if field in item:
                    return item[field]
    return []


def counters_for(observation, objects):
    """Counter annotations are absolute snapshots, never additive transactions."""
    complete = bool(observation.get('stateComplete'))
    # Zero counters in a complete state are implicit. Avoid copying a dense
    # dictionary of every possible counter onto every object and atomic choice.
    result = {identifier: {} if complete else dict.fromkeys(('plus_one','minus_one','stun','loyalty','lore'), None)
              for identifier in objects}
    provenance = {identifier: {} for identifier in objects}
    # The same persistent annotation can also appear among this update's events.
    # Process each ID once and prefer the persistent, currently active snapshot.
    seen = set()
    annotations = list(observation.get('persistentAnnotations', ())) + list(observation.get('annotations', ()))
    for annotation in annotations:
        if 'AnnotationType_Counter' not in annotation.get('type', ()):
            continue
        identity = annotation.get('id')
        if identity is not None and identity in seen:
            continue
        if identity is not None:
            seen.add(identity)
        kind, amount = detail(annotation, 'counter_type'), detail(annotation, 'count')
        if len(kind) != 1 or len(amount) != 1 or type(amount[0]) is not int or amount[0] < 0:
            continue
        name = metadata()['counter_types'].get(str(kind[0]))
        name = counter_name(name) if name else 'arena_counter_' + str(kind[0])
        for identifier in annotation.get('affectedIds', ()):
            if identifier in result:
                result[identifier][name] = amount[0]
                provenance[identifier][name] = dict(arena_type=kind[0], annotation_id=identity)
    for identifier, obj in objects.items():
        if 'loyalty' in obj:
            value = obj['loyalty']
            result[identifier]['loyalty'] = value.get('value', 0) if isinstance(value, dict) else value
    return result, provenance


def live_keywords(obj):
    """Read current server abilities, including granted/removed keywords.

    Missing uniqueAbilities is unknown, not a request to use printed traits.
    Unmapped groups remain in the full ability list for subsequent decoders.
    """
    if 'uniqueAbilities' not in obj:
        return 0, 0
    groups = keyword_groups()
    known = sum(1 << bit for bit in set(groups.values()))
    value = 0
    for ability in obj['uniqueAbilities']:
        bit = groups.get(ability.get('grpId'))
        if bit is not None:
            value |= 1 << bit
    return value, known


def ability_identity(offer, obj=None):
    group = offer.get('abilityGrpId')
    unique = offer.get('uniqueAbilityId')
    if group is None and unique is not None and obj:
        matches = [ability for ability in obj.get('uniqueAbilities', ()) if ability.get('id') == unique]
        if len(matches) == 1:
            group = matches[0].get('grpId')
    if group is None and unique is None:
        return None
    return dict(namespace='arena', group_id=group, unique_id=unique,
                text=metadata()['abilities'].get(str(group)),
                engine_slot=None)


def source_identity(obj, objects, mapping):
    """An ability group ID must not unmask a concealed source permanent."""
    if obj.get('type') != 'GameObjectType_Ability':
        return mapping.get(obj.get('grpId'))
    parent = objects.get(obj.get('parentId'), {})
    if parent.get('isFacedown') and not parent.get('grpId'):
        return None
    group = obj.get('objectSourceGrpId') or parent.get('grpId')
    return mapping.get(group)


def stack_packets(observation, objects, mapping):
    zones = {zone['zoneId']: zone for zone in observation.get('zones', ())}
    stack_ids = [identifier for zone in zones.values() if zone.get('type') == 'ZoneType_Stack'
                 for identifier in zone.get('objectInstanceIds', ()) if identifier in objects]
    stack_set = set(stack_ids)
    targets = {identifier: [] for identifier in stack_ids}
    unknown = set()
    annotations = list(observation.get('persistentAnnotations', ()))
    # Event-only snapshots are used only when there is no active persistent row
    # for that exact source/group. Never consult later responses or frames.
    persistent_keys = {(a.get('affectorId'), tuple(detail(a, 'index')))
                       for a in annotations if 'AnnotationType_TargetSpec' in a.get('type', ())}
    annotations += [a for a in observation.get('annotations', ())
                    if (a.get('affectorId'), tuple(detail(a, 'index'))) not in persistent_keys]
    seen = set()
    for annotation in annotations:
        source = annotation.get('affectorId')
        if source not in targets or 'AnnotationType_TargetSpec' not in annotation.get('type', ()):
            continue
        indices = detail(annotation, 'index')
        index = indices[0] if len(indices) == 1 else None
        for identifier in annotation.get('affectedIds', ()):
            if identifier in (1, 2):
                target = {'Player': 'P' + str(identifier-1)}
            elif identifier in stack_set:
                target = {'Stack': identifier}
            elif identifier in objects:
                target = {'Card': identifier}
            else:
                unknown.add(source)
                continue
            key = source, index, tuple(target.items())
            if key not in seen:
                seen.add(key)
                targets[source].append(dict(group=index, target=target))
        if not annotation.get('affectedIds') or annotation.get('_redacted_references'):
            unknown.add(source)
    packets = []
    for identifier in stack_ids:
        obj = objects[identifier]
        is_ability = obj.get('type') == 'GameObjectType_Ability'
        parent = obj.get('parentId')
        packets.append(dict(id=identifier, card=identifier, source_card=source_identity(obj, objects, mapping),
                            targets=targets[identifier],
                            targets_known=bool(observation.get('stateComplete')) and bool(observation.get('_target_visibility_checked')) and identifier not in unknown,
                            arena_source_id=parent if parent in objects else None,
                            arena_ability=ability_identity({'abilityGrpId': obj.get('grpId')}) if is_ability else None))
    return packets


def normalize_runtime_counters(counters):
    """Expose RustMage's named counters with the same names as Arena facts."""
    result = dict(counters or {})
    named = result.pop('named', None) or []
    if isinstance(named, dict):
        named = named.items()
    for name, amount in named:
        result[counter_name(name)] = amount
    return result
