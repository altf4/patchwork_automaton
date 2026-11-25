"""Separate Arena pool spends from the activations that produce new mana."""
from collections import Counter


def split(selected):
    return ([a for a in selected if a.get('instanceId') is not None],
            [a for a in selected if a.get('instanceId') is None])


def packets(obs, seat):
    """Uniquely identified Pending wrappers for already-produced mana."""
    lots = [m for p in obs.get('players', []) if p.get('systemSeatNumber') == seat
            for m in p.get('manaPool', [])]
    pending = {i for z in obs.get('zones', []) if z.get('type') == 'ZoneType_Pending'
               for i in z.get('objectInstanceIds', [])}
    groups = {}
    for obj in obs.get('gameObjects', []):
        if (obj.get('instanceId') in pending and obj.get('type') == 'GameObjectType_Ability'
                and obj.get('controllerSeatId') == seat):
            groups.setdefault((obj.get('parentId'), obj.get('grpId')), []).append(obj['instanceId'])
    return {ids[0]: (parent, ability) for (parent, ability), ids in groups.items()
            if parent is not None and ability is not None and len(ids) == 1
            and any(m.get('srcInstanceId') == parent and m.get('abilityGrpId') == ability
                    for m in lots)}


def verify(uses, player, events, source, obs):
    """Match an explicit lot reference to both the prior pool and ManaPaid."""
    from .staged_replay import COLORS, PAID_COLORS, details

    if not uses:
        return [], set(), None
    pool = {}
    for lot in player.get('manaPool', []):
        identifier = lot.get('manaId')
        if identifier is not None:
            if identifier in pool:
                return [], set(), 'ambiguous_floating_mana'
            pool[identifier] = lot

    selected = Counter()
    for option in uses:
        identifier = option.get('manaId')
        lot = pool.get(identifier)
        units = option.get('manaPaymentOption', {}).get('mana', [])
        if lot is None or len(units) != 1:
            return [], set(), 'unknown_floating_mana'
        unit = units[0]
        amount = unit.get('count')
        keys = ('manaId', 'color', 'srcInstanceId', 'abilityGrpId')
        if (any(unit.get(k) != lot.get(k) for k in keys)
                or type(amount) is not int or amount <= 0 or lot.get('specs')
                or type(lot.get('count')) is not int):
            return [], set(), 'different_floating_mana'
        selected[identifier] += amount
        if selected[identifier] > lot['count']:
            return [], set(), 'overdrawn_floating_mana'

    spent = Counter()
    parents = set()
    removed = set()
    wrappers = packets(obs, player['systemSeatNumber'])
    for event in events:
        kinds = event.get('type', [])
        if 'AnnotationType_ManaPaid' in kinds:
            d = details(event); ids = d.get('id', [])
            if len(ids) != 1 or ids[0] not in pool:
                continue
            identifier = ids[0]; lot = pool[identifier]
            color = d.get('color', []); count = d.get('count', [1])
            if (event.get('affectedIds') != [source] or event.get('affectorId') != lot.get('srcInstanceId')
                    or len(color) != 1 or color[0] not in PAID_COLORS
                    or 'ManaColor_' + COLORS[PAID_COLORS[color[0]]] != lot.get('color')
                    or len(count) != 1 or type(count[0]) is not int or count[0] < 1):
                return [], set(), 'different_floating_payment'
            spent[identifier] += count[0]
            parents.add((lot.get('srcInstanceId'), lot.get('abilityGrpId')))
        if kinds == ['AnnotationType_AbilityInstanceDeleted']:
            for identifier in event.get('affectedIds', []):
                pair = wrappers.get(identifier)
                if pair is not None and pair[0] == event.get('affectorId') and pair in parents:
                    removed.add(identifier)
    if spent != selected:
        return [], set(), 'unverified_floating_payment'
    return [dict(mana_id=i, count=selected[i]) for i in sorted(selected)], removed, None
