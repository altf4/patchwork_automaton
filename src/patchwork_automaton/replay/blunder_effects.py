"""Spell roles and conservative blunder proofs from pinned RustMage instructions."""

from collections.abc import Mapping
from functools import lru_cache

from .blunder_catalogue import object_definition, spell_registry as _registry


CREATURE, LAND, INDESTRUCTIBLE = 1, 2, 8192
_CAST_FACES = {'Normal', 'Adventure', 'Omen', 'Back'}
_MOVE_TARGETS = {
    'Destroy', 'Exile', 'ExileAllTargets', 'ReturnToHand', 'OwnerLibrary', 'OwnerLibrarySecondFromTop',
    'OwnerLibraryNthFromTop', 'DestroyTargetsAtMostPower', 'DestroyTargetsAtMostManaValue',
    'DestroyAndCreateForController', 'DestroyThenRememberControlledOrToken', 'ExileTargetAndSearchItsController',
    'ExileCreatureAndGraveyard', 'ExileTargetsUntilSourceLeaves', 'DestroyTargetsUnlessGreaterCreaturePower',
}
_TEMPORARY_EXILE = {'BlinkUntilEndStep', 'BlinkExiledTargetsUntilEndStep'}
_DAMAGE_TARGETS = {
    'Damage', 'DamageByGroup', 'DamageDivided', 'DamageDividedScaled', 'DamageScaled',
    'DamageForExcess', 'DamageWithController', 'DamageWithControllerScaled', 'DamageTargetAndController',
    'DamageByTargetPower', 'Fight', 'PowerDamage', 'ScaledPowerDamage', 'CreaturePowerDamageAny',
    'ReflexiveFight',
}
_POWER_DAMAGE_GROUPS = {'GroupsPowerDamage', 'GroupPowerDamage', 'FightForExcess'}
_GROUP_SWEEP = {
    'DestroyAllCreaturesRememberOwned', 'DestroyCreaturesByToughness', 'DestroyCreaturesWithoutKinds',
    'DestroyCreaturesWithPowerAtLeast', 'ChooseNumberDestroyPowerAtLeast', 'ChooseManaValueParityDestroyCreatures',
    'ReturnNonlandNontokenPermanents', 'ReturnCreaturesWithoutSubtype', 'ReturnCreaturesWithoutSubtypes',
    'DamageCreaturesByOutlaw', 'DamageCreaturesExceptControlledTokens',
}
_FILTER_SWEEP = {
    'DamageBattlefield', 'DamageBattlefieldScaled', 'DamageBattlefieldAndTargets', 'DamageBattlefieldExceptSubtype',
    'MoveBattlefield', 'ReturnBattlefield', 'ExileBattlefieldUntilSourceLeaves',
    'ReturnBattlefieldCountOpposingControllers',
}
_TARGET_GROW = {'Grow', 'GrowScaled', 'GrowUntilNextTurn', 'TargetStatsUntilNextTurn'}
_GROUP_GROW = {
    'GrowCreatures', 'GrowCreaturesScaled', 'GrowPlayerCreatures', 'GrowPermanentGroup', 'GrowPermanentGroupScaled',
    'ModifyPlayerCreatures', 'ModifyPlayerCreaturesScaled',
}
_COUNTERS = {
    'PutCreatureCounters', 'PutCreatureCountersAndRemember', 'PutPermanentGroupCounters',
    'PutPermanentCountersScaled', 'PutRememberedPermanentCounters', 'DistributeCounters',
    'DistributeCountersX', 'DistributeCountersAmongPermanents', 'PutPlayerCreatureCounters',
}
_TARGET_COUNTERS = {
    'PutCounters', 'PutCountersOnTargetGroup', 'PutCountersOnTargetsByController', 'PutCountersScaled',
}
_ROLE_ATTACHMENTS = {'CreateRole', 'CreateRoleReflexive', 'CreateRolesMatching'}
_IMMEDIATE_REFLEXIVES = {'Reflexive', 'MayDiscardNonlandReflexive', 'CreateRoleReflexive'}
_BOARD_ZONES = {'battlefield', 'any'}
_BATTLEFIELD_MOVES = {'Destroy', 'Exile', 'ReturnToHand', 'ShuffleIntoLibrary', 'Sacrifice'}
_OPTIONAL_JUMPS = {
    'If', 'IfGift', 'IfAmountAtLeast', 'IfKicked', 'IfBargained', 'May', 'MayDraw', 'MayPlayer',
}


def _target_zones(branch):
    return set(branch.get('target_zones', ()))


def _targets_battlefield(branch, group):
    groups = branch.get('target_groups', ())
    return (type(group) is int and 0 <= group < len(groups)
            and bool(_BOARD_ZONES.intersection(groups[group]['zones'])))


def _selector_accepts_creature(selector):
    kind = selector.get('kind')
    if kind in ('Creature', 'CreatureOrVehicle', 'Any'):
        return True
    if kind == 'Object':
        kinds = selector.get('kinds', 0)
        return selector.get('zone') == 'battlefield' and (not kinds or bool(kinds & CREATURE))
    if kind == 'Restricted':
        return _selector_accepts_creature(selector['base'])
    if kind == 'Union':
        return any(_selector_accepts_creature(member) for member in selector['selectors'])
    return False


def _targets_existing_creature(branch, group):
    return (_targets_battlefield(branch, group)
            and _selector_accepts_creature(branch['target_groups'][group]['selector']))


def _reachable_steps(program):
    """Follow selected target groups and prior animation through each reachable path."""
    pending = [(0, 0, frozenset())]
    visited = set()
    while pending:
        state = pending.pop()
        index, group, animated = state
        if index >= len(program) or state in visited:
            continue
        visited.add(state)
        step = program[index]
        op = step['op']
        yield step, group, animated
        if op == 'SelectGroup':
            group = step['group']
        elif op == 'AnimateEarthbendTargets':
            animated = animated | {group}
        skip = step.get('skip')
        if type(skip) is int and skip >= 0 and op in (_OPTIONAL_JUMPS | {'Skip'}):
            pending.append((index + 1 + skip, group, animated))
        if op != 'Skip':
            pending.append((index + 1, group, animated))


def _could_hit_creatures(filters):
    return any(
        flt['relation'] != 0 and (
            flt['kinds'] & CREATURE or (flt['kinds'] == 0 and flt.get('subtype') not in ('Spacecraft', 'Vehicle'))
        )
        for flt in filters
    )


def _positive_amount(amount):
    return amount > 0 if type(amount) is int else isinstance(amount, Mapping)


def _negative_group_counter(step):
    if step.get('kind') != 'MinusOne' or not _positive_amount(step.get('amount')):
        return False
    op = step['op']
    if op in ('PutCreatureCounters', 'PutCreatureCountersAndRemember'):
        return step['filter']['relation'] != 0
    if op == 'PutPermanentGroupCounters':
        return _could_hit_creatures(step['filters'])
    return op == 'PutPlayerCreatureCounters' and step['players'] != 'Controller'


def _sweep_op(instruction):
    op = instruction['op']
    if instruction.get('scope') == 'CreatureSet' and instruction.get('move') in _BATTLEFIELD_MOVES:
        return True
    if op in _GROUP_SWEEP:
        return True
    if op in _FILTER_SWEEP:
        return _could_hit_creatures(instruction.get('filters', ()))
    if _negative_group_counter(instruction):
        return True
    if op == 'CreaturePowerDamageBatch':
        return instruction.get('recipient_scope') == 'OtherCreatures'
    if op == 'DamagePlayerCreatures':
        return instruction.get('players') != 'Controller' and instruction['amount'] > 0
    if op == 'DamagePlayerPermanents' or instruction.get('scope') == 'PlayerCreatures':
        return (instruction.get('players') not in (None, 'Controller')
                and bool(instruction.get('kinds', 0) & CREATURE)
                and _positive_amount(instruction.get('amount')))
    if op not in _GROUP_GROW or instruction.get('players') == 'Controller':
        return False
    return (instruction.get('filter', {}).get('relation') != 0 and
        instruction.get('toughness', instruction.get('toughness_per_count', 0)) < 0
    )


def _has_positive_stats(instruction):
    return (instruction.get('power') or 0) > 0 or (instruction.get('toughness') or 0) > 0


def _counts_as_pump(step, branch, active_group, animated):
    if step.get('kind') != 'PlusOne' or step.get('amount') == 0:
        return False
    op = step['op']
    if op in _COUNTERS:
        return True
    if op not in _TARGET_COUNTERS:
        return False
    group = step.get('group', active_group)
    return (group == active_group and group not in animated and _targets_battlefield(branch, group)
            and step.get('subject', 'Targets') == 'Targets')


def _target_counter_removes(step, branch, active_group, animated):
    if (step['op'] not in _TARGET_COUNTERS or step.get('kind') != 'MinusOne'
            or step.get('subject', 'Targets') != 'Targets' or not _positive_amount(step.get('amount'))):
        return False
    group = step.get('group', active_group)
    return (group not in animated and _targets_existing_creature(branch, group)
            and not branch['target_groups'][group].get('own_only')
            and (step['op'] != 'PutCountersOnTargetsByController' or step.get('relation') != 'You'))


def _branch_roles(branch, reflexives):
    roles = set()
    battlefield = bool(_target_zones(branch) & _BOARD_ZONES)
    groups = branch.get('target_groups', ())
    for instruction, active_group, animated in _reachable_steps(branch['program']):
        op = instruction['op']
        if _sweep_op(instruction):
            roles.add('sweeper')
        if op in _MOVE_TARGETS and battlefield:
            roles.add('removal')
        move = instruction.get('move')
        if (move in _BATTLEFIELD_MOVES and instruction.get('scope') == 'Targets'
                and _targets_battlefield(branch, active_group)
                and (move != 'Exile' or not groups[active_group].get('own_only'))):
            roles.add('removal')
        if (op in _TEMPORARY_EXILE and _targets_battlefield(branch, active_group)
                and not groups[active_group].get('own_only')):
            roles.add('removal')
        if op in _DAMAGE_TARGETS and battlefield:
            roles.add('removal')
        if op in _POWER_DAMAGE_GROUPS and _targets_battlefield(branch, instruction.get('recipient')):
            roles.add('removal')
        if op == 'CreaturePowerDamageBatch' and _targets_battlefield(branch, instruction.get('recipient_group')):
            roles.add('removal')
        if (op == 'ChooseObjects' and instruction.get('kind') == 'DamageAmongTargetGroup'
                and instruction.get('damage', 0) > 0 and _targets_battlefield(branch, instruction.get('group'))):
            roles.add('removal')
        if (op == 'SacrificeGreatestPower' or (
            op in ('ChooseObjects', 'ChooseHalf', 'ChooseHalfRoundedUp')
            and instruction.get('kind') in ('Sacrifice', 'ExileCreatureAndGraveyard', 'ExileCreatureAndGraveyardForPlayer')
        )) and instruction.get('players') != 'Controller':
            roles.add('removal')
        if op in _TARGET_GROW | _GROUP_GROW or op == 'GrowByPower':
            power = instruction.get('power', instruction.get('power_per_count', 0))
            toughness = instruction.get('toughness', instruction.get('toughness_per_count', 0))
            if power > 0 or toughness > 0:
                roles.add('pump')
            if toughness < 0 and battlefield and op in _TARGET_GROW:
                roles.add('removal')
        if _counts_as_pump(instruction, branch, active_group, animated):
            roles.add('pump')
        if _target_counter_removes(instruction, branch, active_group, animated):
            roles.add('removal')
        if (op == 'ChooseObjects' and instruction.get('scope') == 'ChosenCreatures'
                and instruction.get('kind') == 'PowerDifferenceBoost' and instruction['amount'] == 2):
            roles.add('pump')
        if op in ('MultiplyTargetStats', 'GrowEventPowerToughnessDifference'):
            roles.add('pump')
        if op in _ROLE_ATTACHMENTS and (op == 'CreateRolesMatching' or (
            instruction.get('subject') == 'Targets' and battlefield
        )) and _has_positive_stats(instruction):
            roles.add('pump')
        if op in ('SetBaseStats', 'SetBaseStatsPermanent') and instruction.get('subject') == 'Targets' and battlefield:
            toughness = instruction.get('toughness')
            if toughness is not None and toughness <= 0:
                roles.add('removal')
            elif _has_positive_stats(instruction):
                roles.add('pump')
        if (op == 'AnimateTargets' and instruction.get('subject') == 'Targets'
                and _targets_existing_creature(branch, active_group) and _has_positive_stats(instruction)):
            roles.add('pump')
        if op in _IMMEDIATE_REFLEXIVES:
            nested = reflexives.get(str(instruction.get('ability')))
            if nested is not None:
                roles.update(_branch_roles(nested, {}))
    return roles


@lru_cache(maxsize=None)
def spell_roles(name):
    """Return broad semantic roles across the compiled spell's modes."""
    recipe = _registry().get(name)
    if recipe is None:
        return frozenset()
    branches = ([recipe['plain']] if recipe.get('plain') is not None else []) + recipe.get('modes', [])
    return frozenset(role for branch in branches for role in _branch_roles(branch, recipe.get('reflexives', {})))


def _selected(item):
    if item.get('kind') != 'Spell' or item.get('is_copy') or item.get('copy_event'):
        return None, None
    cast = item.get('cast') or {}
    if cast.get('caster', item.get('controller')) != item.get('controller'):
        return None, None
    if cast.get('face', 'Normal') not in _CAST_FACES or cast.get('method', 'Normal') != 'Normal':
        return None, None
    if cast.get('origin', 'Hand') != 'Hand':
        return None, None
    recipe = _registry().get((item.get('source') or {}).get('card'))
    if not recipe or recipe.get('has_additional_cost') or item.get('paid_additional_cost'):
        return None, None
    mode = item.get('mode')
    if mode is None:
        return recipe, recipe.get('plain')
    modes = recipe.get('modes', ())
    return recipe, modes[mode] if type(mode) is int and 0 <= mode < len(modes) else None


def _gift_declined(recipe, item):
    return not recipe.get('has_gift') or (item.get('cast') or {}).get('gift') == 'Declined'


def _active_program(recipe, branch, item):
    """Follow only branches whose choice is known from the committed cast."""
    ip = 0
    program = branch['program']
    active = []
    while ip < len(program):
        instruction = program[ip]
        ip += 1
        op = instruction['op']
        if op == 'GiveGift' and _gift_declined(recipe, item):
            continue
        if op == 'IfGift':
            promised, skip = instruction.get('promised'), instruction.get('skip')
            if type(promised) is not bool or type(skip) is not int or skip < 0:
                return ()
            if promised == _gift_declined(recipe, item):
                ip += skip
        elif op == 'Skip':
            skip = instruction.get('skip')
            if type(skip) is not int or skip < 0:
                return ()
            ip += skip
        else:
            active.append(instruction)
    return active


def _target_stats(instruction):
    op = instruction['op']
    return op == 'TargetStatsUntilNextTurn' or (op == 'Grow' and instruction.get('subject') == 'Targets')


def _positive_pump(instruction):
    op = instruction['op']
    if _target_stats(instruction):
        power, toughness = instruction['power'], instruction['toughness']
        return power >= 0 and toughness >= 0 and power + toughness > 0
    if op == 'CreateRole' and instruction.get('subject') == 'Targets':
        power, toughness = instruction.get('power'), instruction.get('toughness')
        return (type(power) is int and type(toughness) is int and power >= 0 and toughness >= 0
                and power + toughness > 0 and instruction.get('has_other_effects') is False
                and _safe_pump_keywords(instruction))
    return (op == 'PutCounters' and instruction.get('subject') == 'Targets'
            and instruction.get('kind') == 'PlusOne' and instruction.get('amount', 0) > 0)


def _pump_rider(instruction):
    return (instruction['op'] in ('GrantKeywords', 'GrantKeywordsUntilNextTurn')
            and instruction.get('subject') == 'Targets'
            and _safe_pump_keywords(instruction))


# Exact beneficial stat-grant keywords on the pinned runtime. Restrictions,
# absent dimensions, or newly added keyword bits abstain.
_BENEFICIAL_KEYWORDS = (
    1 | 2 | 4 | 8 | 32 | 64 | 128 | 256 | 512 | 1024 | 4096 | 8192 | 16384 | 32768
)
_PROTECTION_EVERYTHING = 1 << 27
_PROTECTION_OPPONENTS = 1 << 46
_LIVE_SWEEPS = {
    'MoveBattlefield', 'DamageBattlefield', 'DamageBattlefieldScaled', 'DamageBattlefieldExceptSubtype',
    'DamageCreaturesByOutlaw', 'DamagePlayerPermanents', 'GrowCreatures', 'GrowPlayerCreatures',
    'DestroyCreaturesByToughness',
    'DestroyAllCreaturesRememberOwned', 'DestroyCreaturesWithoutKinds', 'DestroyCreaturesWithPowerAtLeast',
    'ChooseNumberDestroyPowerAtLeast', 'ChooseManaValueParityDestroyCreatures',
}
_DAMAGE_SWEEPS = {
    'DamageBattlefield', 'DamageBattlefieldScaled', 'DamageBattlefieldExceptSubtype',
    'DamageCreaturesByOutlaw', 'DamagePlayerPermanents',
}
_LIVE_COUNTER_SWEEPS = {'PutCreatureCounters', 'PutCreatureCountersAndRemember', 'PutPermanentGroupCounters',
                        'PutPlayerCreatureCounters'}
_COUNTER_STATE_CHANGES = ('creature_counter_increases', 'permanent_counter_increases', 'resolved_stat_subjects',
                          'live_static_sources')
_OUTLAW_SUBTYPES = frozenset(('Assassin', 'Mercenary', 'Pirate', 'Rogue', 'Warlock'))


def _safe_pump_keywords(instruction):
    keywords = instruction.get('keywords')
    return type(keywords) is int and not (keywords & ~_BENEFICIAL_KEYWORDS)


def _independent_caster_gain(instruction):
    return (instruction['op'] in ('Draw', 'GainLife') and instruction.get('players') == 'Controller'
            and type(instruction.get('amount')) is int and instruction['amount'] > 0)


def _minus_one_amount(instruction, item):
    if instruction.get('kind') != 'MinusOne':
        return None
    amount = instruction.get('amount')
    if isinstance(amount, Mapping) and amount.get('kind') == 'ChosenX':
        amount = item.get('x')
    return amount if type(amount) is int and amount > 0 else None


def _live_counter_sweep(instruction):
    return (instruction['op'] in _LIVE_COUNTER_SWEEPS and _negative_group_counter(instruction)
            and _minus_one_amount(instruction, {}) is not None
            and (instruction['op'] != 'PutPlayerCreatureCounters'
                 or instruction['players'] in ('Each', 'Opponent', 'Targeted')))


def _live_target_counter(instruction, branch, item):
    group = instruction.get('group', 0)
    return (instruction['op'] in _TARGET_COUNTERS and instruction.get('subject', 'Targets') == 'Targets'
            and len(branch.get('target_groups', ())) == 1 and group == 0
            and _targets_existing_creature(branch, group) and _minus_one_amount(instruction, item) is not None
            and (instruction['op'] != 'PutCountersOnTargetsByController'
                 or instruction.get('relation') in ('Any', 'You')))


def _live_sweep(instruction):
    if instruction.get('include_players'):
        return False
    if _live_counter_sweep(instruction):
        return True
    group_destruction = instruction.get('scope') == 'CreatureSet' and instruction.get('move') == 'Destroy'
    return (instruction['op'] in _LIVE_SWEEPS or group_destruction) and _sweep_op(instruction)


def _sweep_program(program):
    if len(program) == 1:
        return _live_sweep(program[0])
    if all(effect['op'] in _DAMAGE_SWEEPS and _live_sweep(effect) for effect in program):
        return True
    # Accept a preparatory indestructible strip only when it has the same
    # recipients as the destruction. Additional effects need their own proof.
    if len(program) != 2:
        return False
    strip, removal = program
    return (strip['op'] == 'RemovePermanentGroupKeywords' and strip.get('keywords') == INDESTRUCTIBLE
            and removal['op'] == 'MoveBattlefield' and removal.get('exile') is False
            and _live_sweep(removal) and strip.get('filters') == removal['filters'])


def _profile(item):
    recipe, branch = _selected(item)
    if branch is None:
        return None
    program = _active_program(recipe, branch, item)
    if not program or any(step.get('unsupported') for step in program):
        return None
    single_group = len(branch.get('target_groups', ())) == 1
    if any(_positive_pump(i) for i in program) and all(
        _positive_pump(i) or _pump_rider(i) or _independent_caster_gain(i)
        or (single_group and i['op'] == 'Untap') for i in program
    ):
        return 'pump', program, branch
    if _sweep_program(program) and not (
        recipe.get('payment_side_effects') and any(_live_counter_sweep(i) for i in program)
    ):
        return 'sweeper', program, branch
    if len(program) != 1:
        return None
    effect = program[0]
    op = effect['op']
    if op in ('Destroy', 'Exile', 'ExileAllTargets'):
        return 'removal', program, branch
    if op == 'Damage' and effect.get('amount', 0) > 0:
        return 'damage', program, branch
    if not recipe.get('payment_side_effects') and _live_target_counter(effect, branch, item):
        return 'negative_counters', program, branch
    if _target_stats(effect) and effect.get('power', 0) <= 0 and effect.get('toughness', 0) < 0:
        return 'shrink', program, branch
    return None


def supported_effect_cast(item):
    """Whether this exact committed spell has a supported diagnostic effect."""
    return _profile(item) is not None


def _unattached(obj, field):
    return obj.get('attached_to') is None and not any(
        o.get('attached_to') is not None and o['attached_to'] in (obj['id'], obj['reference']) for o in field
    )


def _live_targets(item, field):
    objects = {obj['id']: obj for obj in field}
    targets = []
    for row in item.get('targets', ()):
        target = row['target']
        obj = objects.get(target.get('Card')) if isinstance(target, Mapping) else None
        if (obj is None or not obj['kinds'] & CREATURE or obj.get('phased_out')
                or obj.get('owner') != obj['controller'] or not _unattached(obj, field)):
            return ()
        if row.get('object') != obj.get('reference'):
            return ()
        targets.append(obj)
    return targets


def _has_shield_counter(obj):
    named = (obj.get('counters') or {}).get('named') or ()
    return any(kind == 'Shield' and amount > 0 for kind, amount in named)


def _destruction_prevented(obj):
    return bool(obj.get('keywords', 0) & INDESTRUCTIBLE) or _has_shield_counter(obj)


def _can_replace_destruction(obj, field):
    if not (obj.get('counters') or {}).get('plus_one'):
        return False
    for provider in field:
        if provider['id'] == obj['id'] or provider['controller'] != obj['controller'] or provider.get('phased_out'):
            continue
        native = object_definition(provider)
        if native is None or 'SaveOtherPlusOneCreatureFromDestruction' in native['statics']:
            return True
    return False


def _dies_to_state_based_actions(obj, field, toughness, damage):
    # Shield prevents an incoming damage/destruction effect. A reduction does
    # neither, even when existing damage becomes lethal at the next SBA.
    if toughness <= 0:
        return True
    # Destruction checks for the existing +1/+1 counters before cancelling
    # them against opposing -1/-1 counters.
    return (damage >= toughness and not (obj.get('keywords', 0) & INDESTRUCTIBLE)
            and not _can_replace_destruction(obj, field))


def _counter_placement_known(raw, field, creatures):
    if any(raw.get(key) for key in _COUNTER_STATE_CHANGES):
        return False
    for provider in field:
        if provider.get('phased_out'):
            continue
        native = object_definition(provider)
        if native is None or native.get('has_counter_replacement') or native.get('has_static_modifiers'):
            return False
        kinds = native.get('counter_prohibition_kinds', 0)
        attached = provider.get('attached_to')
        if any(kinds & obj['kinds'] or (native.get('attached_counter_prohibition') and attached is not None
               and attached in (obj['id'], obj['reference'])) for obj in creatures):
            return False
    return True


def _could_have_subtype(obj, subtype):
    granted = obj.get('granted_subtypes') or {}
    added = granted.get('added') or ()
    if (subtype in added or granted.get('chosen') == subtype or granted.get('all_creature_types')
            or subtype in (granted.get('additional_creature_types') or ()) or granted.get('creature_types')):
        return True
    if obj.get('temporary_copy') or obj.get('copy_recipe') or obj.get('face'):
        return True
    card = object_definition(obj)
    if card is None:
        return True
    if granted.get('suppress_printed'):
        return False
    return subtype in card['subtypes'] or card.get('changeling', False)


def _outlaw_status(obj):
    granted = obj.get('granted_subtypes') or {}
    if granted.get('land_only') or (granted.get('card_types', CREATURE) & CREATURE) == 0:
        return False
    if granted.get('all_creature_types') or granted.get('chosen') in _OUTLAW_SUBTYPES:
        return True
    if any(_OUTLAW_SUBTYPES.intersection(granted.get(key) or ())
           for key in ('added', 'additional_creature_types', 'creature_types')):
        return True
    if granted.get('suppress_printed') or granted.get('creature_types') is not None:
        return False
    if obj.get('temporary_copy') or obj.get('copy_recipe') or obj.get('face'):
        return None
    card = object_definition(obj)
    if card is None:
        return None
    # Printed changeling supplies every creature type unless a subtype-
    # replacing effect has already supplied the effective types above.
    return card['changeling'] or bool(_OUTLAW_SUBTYPES.intersection(card['subtypes']))


def _could_match_filter(obj, flt, seat):
    kinds = flt['kinds']
    if flt['relation'] in (0, 1) and (obj['controller'] == seat) != (flt['relation'] == 0):
        return False
    if kinds and not obj['kinds'] & kinds:
        return False
    if flt.get('nonland') and obj['kinds'] & LAND:
        return False
    if flt.get('tapped') is not None and 'tapped' in obj and flt['tapped'] != obj['tapped']:
        return False
    subtype = flt.get('subtype')
    # Keep uncertain mana-value, subtype, and replacement cases as possible
    # affected objects. A superset can only suppress an empty-board claim.
    return subtype is None or _could_have_subtype(obj, subtype)


def _could_match_creature_filter(obj, flt, seat):
    relation = flt['relation']
    if not obj['kinds'] & CREATURE or (relation in (0, 1) and (obj['controller'] == seat) != (relation == 0)):
        return False
    if flt.get('artifact') and not obj['kinds'] & 16:
        return False
    if flt.get('attacking') and obj.get('attacking') is False:
        return False
    tokens = flt.get('tokens')
    if tokens is not None and 'token' in obj and bool(obj['token']) != tokens:
        return False
    keyword = flt.get('keyword', 0)
    if keyword and 'keywords' in obj and obj['keywords'] & keyword != keyword:
        return False
    subtype = flt.get('subtype')
    return subtype is None or _could_have_subtype(obj, subtype)


def _could_hit_permanent(obj, effect, seat):
    if obj.get('phased_out'):
        return False
    if effect['op'] in _FILTER_SWEEP or 'filters' in effect:
        return any(_could_match_filter(obj, flt, seat) for flt in effect.get('filters') or ())
    if effect['op'] == 'DamagePlayerPermanents':
        return bool(obj['kinds'] & effect['kinds']) and (
            effect['players'] != 'Opponent' or obj['controller'] != seat
        )
    if not obj['kinds'] & CREATURE:
        return False
    if effect['op'] in ('PutCreatureCounters', 'PutCreatureCountersAndRemember'):
        return _could_match_creature_filter(obj, effect['filter'], seat)
    if effect['op'] == 'PutPlayerCreatureCounters':
        return effect['players'] != 'Opponent' or obj['controller'] != seat
    if effect['op'] == 'DamageCreaturesByOutlaw':
        outlaw = _outlaw_status(obj)
        return outlaw is None or outlaw == effect.get('outlaw')
    # Other sweep instructions affect creatures or a subset of them. Include
    # every creature when membership in that subset is uncertain.
    return True


def _could_hit_enemy(item, effect, field):
    seat = item['controller']
    if (effect['op'] in _FILTER_SWEEP or 'filters' in effect) and (
            not effect.get('filters') or effect.get('players') is not None):
        return True
    return any(obj['controller'] != seat and _could_hit_permanent(obj, effect, seat) for obj in field)


def _has_alternative_creature(cast, field, branch, target_seat):
    groups = branch.get('target_groups', ())
    if len(groups) != 1 or groups[0]['maximum'] != 1:
        return False
    if target_seat == cast.get('seat') and groups[0]['minimum'] == 0:
        return True
    choices = {t.get('Card') for t in cast.get('effect_target_choices', ()) if isinstance(t, Mapping)}
    before = {o['id']: o['reference'] for o in cast['field'] if o['id'] in choices}
    return any(o['id'] in before and o['reference'] == before[o['id']] and o['controller'] == target_seat
               and o['kinds'] & CREATURE and not o.get('phased_out') for o in field)


def _role_can_attach(role, obj, seat):
    kinds = role.get('aura_kinds')
    relation = role.get('aura_relation')
    colors = role.get('token_colors')
    if type(kinds) is not int or type(colors) is not int or relation not in (-1, 0, 1):
        return False
    friendly = obj['controller'] == seat
    keywords = obj.get('keywords', 0)
    protection = _PROTECTION_EVERYTHING | (_PROTECTION_OPPONENTS if not friendly else 0)
    return (bool(obj['kinds'] & kinds) and (relation == -1 or friendly == (relation == 0))
            and not (keywords & protection) and not ((keywords >> 32) & colors))


def _role_targeting_mistake(roles, targets, cast, field, branch):
    # The caster keeps control of the new enchantment even on an opposing
    # creature. Require legal friendly recipients for the same number of
    # tokens, so that getting a permanent is independent of the target choice.
    groups = branch.get('target_groups', ())
    if len(groups) != 1:
        return False
    seat = cast['seat']
    if any(not _role_can_attach(role, obj, seat) for role in roles for obj in targets):
        return False
    choices = {t.get('Card') for t in cast.get('effect_target_choices', ()) if isinstance(t, Mapping)}
    before = {o['id']: o for o in cast['field']}
    count = 0
    for obj in field:
        previous = before.get(obj['id'])
        if (obj['id'] in choices and previous is not None and previous['reference'] == obj['reference']
                and obj['controller'] == previous['controller'] == obj['owner'] == seat
                and not obj.get('phased_out') and not previous.get('phased_out')
                and obj['kinds'] & previous['kinds'] & CREATURE
                and _unattached(obj, field) and _unattached(previous, cast['field'])
                and all(_role_can_attach(role, obj, seat) and _role_can_attach(role, previous, seat) for role in roles)):
            count += 1
    return count >= len(targets)


def _untap_has_no_effect(program, creatures, before):
    if not any(step['op'] == 'Untap' for step in program):
        return True
    prior = {obj['id']: obj for obj in before if obj.get('tapped') is False}
    return all(obj.get('tapped') is False and obj['id'] in prior
               and obj['reference'] == prior[obj['id']]['reference'] for obj in creatures)


def classify_spell_blunder(raw, item, cast):
    """Confirm a recognized mistake using the native target and public board."""
    from .blunder_rules import _field_payoff, _harmful_body

    seat = item.get('controller')
    if seat not in ('P0', 'P1') or cast.get('clear_stack') is not True:
        return None
    profile = _profile(item)
    if profile is None or any(raw.get(k) for k in ('retarget', 'temporary_controls', 'delayed_returns',
                                                   'delayed_sacrifices', 'death_exile_replacements',
                                                   'replacement_choice', 'zone_replacement_choice')):
        return None
    before = cast.get('field')
    if before is None:
        return None
    field = [obj for obj in raw['objects'] if obj['zone'] == 'Battlefield']
    kind, program, branch = profile
    alternate_face = (item.get('cast') or {}).get('face', 'Normal') != 'Normal'
    ops = {step['op'] for step in program}
    effects = {'cast'}
    if kind != 'sweeper':
        effects.add('target')
    if kind in ('removal', 'damage', 'shrink', 'negative_counters', 'sweeper'):
        effects.add('death')
    if kind == 'damage' or ops & _DAMAGE_SWEEPS:
        effects.add('damage')
    if 'Draw' in ops:
        effects.add('library')
    if 'CreateRole' in ops:
        effects.add('entry')
    if ops & (_TARGET_COUNTERS | _LIVE_COUNTER_SWEEPS):
        effects.add('counters')
    if any(_field_payoff(obj, effects, seat) for obj in (*before, *field)):
        return None
    targets = item.get('targets', ())
    if kind == 'sweeper':
        sweeps = [i for i in program if _live_sweep(i)]
        opposing_player_target = (len(sweeps) == 1 and sweeps[0]['op'] in ('GrowPlayerCreatures',
                                                                          'PutPlayerCreatureCounters')
                                   and sweeps[0].get('players') == 'Targeted'
                                   and len(targets) == 1
                                   and targets[0]['target'] == {'Player': 'P1' if seat == 'P0' else 'P0'})
        forbidden = any(_harmful_body(o) for o in (*before, *field) if o['controller'] == seat
                        and any(_could_hit_permanent(o, effect, seat) for effect in sweeps))
        if (alternate_face or (targets and not opposing_player_target) or forbidden
                or ('damage' in effects and (item.get('source_keywords') or any(raw.get(key) for key in (
                    'creature_damage_shields', 'damage_doublers', 'damage_prevention'))))
                or any(_could_hit_enemy(item, effect, side) for effect in sweeps for side in (before, field))):
            return None
        return dict(kind='empty_creature_sweeper',
                    reason='The sweep could affect no opposing permanent at announcement or commitment.')
    if kind == 'damage' and len(targets) == 1 and targets[0]['target'] == {'Player': seat}:
        if not alternate_face and not item.get('source_keywords'):
            return dict(kind='burn_self', target={'Player': seat}, reason='A direct damage spell targets its caster.')
    creatures = _live_targets(item, field)
    if not creatures or any(_harmful_body(obj) for obj in creatures):
        return None
    target = dict(targets[0]['target'])
    if kind == 'pump' and all(obj['controller'] != seat for obj in creatures):
        if not _untap_has_no_effect(program, creatures, before):
            return None
        roles = [i for i in program if i['op'] == 'CreateRole']
        if roles and not _role_targeting_mistake(roles, creatures, cast, field, branch):
            return None
        if (alternate_face or any(_independent_caster_gain(i) for i in program)) and not (
            len(creatures) == 1 and _has_alternative_creature(cast, field, branch, seat)
        ):
            return None
        return dict(kind='pump_opposing_creature', target=target,
                    reason='The chosen target gives the spell’s stat increases to an opposing creature.')
    if any(obj['controller'] != seat for obj in creatures) or kind == 'pump':
        return None
    enemy = 'P1' if seat == 'P0' else 'P0'
    if alternate_face and not _has_alternative_creature(cast, field, branch, enemy):
        return None
    effect = program[0]
    if effect['op'] == 'Destroy' and any(_destruction_prevented(obj) or _can_replace_destruction(obj, field)
                                         for obj in creatures):
        return None
    if kind == 'damage':
        if (item.get('source_keywords') or any(raw.get(key) for key in
                                               ('creature_damage_shields', 'damage_doublers', 'damage_prevention'))
                or any(_has_shield_counter(obj) or not _dies_to_state_based_actions(
                    obj, field, obj['toughness'], obj.get('damage', 0) + effect['amount']
                ) for obj in creatures)):
            return None
    if kind == 'shrink':
        if not all(_dies_to_state_based_actions(obj, field, obj['toughness'] + effect['toughness'],
                                               obj.get('damage', 0)) for obj in creatures):
            return None
    if kind == 'negative_counters':
        amount = _minus_one_amount(effect, item)
        if (not _counter_placement_known(raw, (*before, *field), creatures)
                or not all(_dies_to_state_based_actions(obj, field, obj['toughness'] - amount,
                                                       obj.get('damage', 0)) for obj in creatures)):
            return None
    return dict(kind='remove_own_creature', target=target, reason='The chosen removal affects only the caster’s creatures.')
