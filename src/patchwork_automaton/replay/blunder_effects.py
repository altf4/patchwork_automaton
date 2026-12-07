"""Spell roles and conservative blunder proofs from pinned RustMage instructions."""

from collections.abc import Mapping
from functools import lru_cache
import gzip
from importlib.resources import files
import json

from .tactical_standard_pool import standard_pool_provenance, standard_role_cards


CREATURE, LAND, INDESTRUCTIBLE = 1, 2, 8192
_PACKAGE = 'patchwork_automaton'
_ASSET = 'data/blunder-spell-effects.json.gz'
_CATALOGUE_VERSION = 'b56ca2fdc323813eb5751bcd116a3fbbddbf20e7a97c224f24e354b88da9fc4a'
_CAST_FACES = {'Normal', 'Adventure', 'Omen', 'Back'}
_MOVE_TARGETS = {
    'Destroy', 'Exile', 'ExileAllTargets', 'ReturnToHand', 'OwnerLibrary', 'OwnerLibrarySecondFromTop',
    'OwnerLibraryNthFromTop', 'DestroyTargetsAtMostPower', 'DestroyTargetsAtMostManaValue',
    'DestroyAndCreateForController', 'DestroyThenRememberControlledOrToken', 'ExileTargetAndSearchItsController',
    'ExileCreatureAndGraveyard', 'ExileTargetsUntilSourceLeaves',
}
_DAMAGE_TARGETS = {
    'Damage', 'DamageByGroup', 'DamageDivided', 'DamageDividedScaled', 'DamageScaled',
    'DamageForExcess', 'DamageWithController', 'DamageWithControllerScaled', 'DamageTargetAndController',
    'DamageByTargetPower', 'Fight', 'PowerDamage', 'ScaledPowerDamage', 'CreaturePowerDamageAny',
}
_GROUP_SWEEP = {
    'DestroyAllCreaturesRememberOwned', 'DestroyCreaturesByToughness', 'DestroyCreaturesWithoutKinds',
    'DestroyCreaturesWithPowerAtLeast', 'ChooseNumberDestroyPowerAtLeast', 'ChooseManaValueParityDestroyCreatures',
    'ReturnNonlandNontokenPermanents',
}
_FILTER_SWEEP = {
    'DamageBattlefield', 'DamageBattlefieldScaled', 'DamageBattlefieldAndTargets',
    'MoveBattlefield', 'ReturnBattlefield', 'ExileBattlefieldUntilSourceLeaves',
}
_TARGET_GROW = {'Grow', 'GrowScaled', 'GrowUntilNextTurn', 'TargetStatsUntilNextTurn'}
_GROUP_GROW = {
    'GrowCreatures', 'GrowCreaturesScaled', 'GrowPlayerCreatures', 'GrowPermanentGroup', 'GrowPermanentGroupScaled',
    'ModifyPlayerCreatures', 'ModifyPlayerCreaturesScaled',
}
_COUNTERS = {
    'PutCounters', 'PutCreatureCounters', 'PutCreatureCountersAndRemember', 'PutPermanentGroupCounters',
    'PutPermanentCountersScaled', 'PutRememberedPermanentCounters', 'DistributeCounters',
    'DistributeCountersX', 'DistributeCountersAmongPermanents',
}


@lru_cache(maxsize=1)
def _registry():
    with files(_PACKAGE).joinpath(_ASSET).open('rb') as resource:
        with gzip.open(resource, 'rt', encoding='utf-8') as stream:
            asset = json.load(stream)
    pin = standard_pool_provenance()
    if (asset['format'] != 1 or asset['catalogue_version'] != _CATALOGUE_VERSION
            or asset['rustmage_revision'] != pin['revision'] or asset['catalogue_sha256'] != pin['catalogue_sha256']):
        raise ValueError('Spell effects require the pinned RustMage catalogue')
    records = asset['cards']
    # The wire identity uniquely identifies a rules definition. The printed
    # alias exposes inset spell faces to set audits without changing wire lookup.
    aliases = {entry['name']: entry for entry in records.values() if entry.get('name')}
    return aliases | records


@lru_cache(maxsize=1)
def _cards_by_name():
    return {card.name: card for card in standard_role_cards()}


def _target_zones(branch):
    return set(branch.get('target_zones', ()))


def _could_hit_creatures(filters):
    return any(
        flt['relation'] != 0 and (
            flt['kinds'] & CREATURE or (flt['kinds'] == 0 and flt.get('subtype') not in ('Spacecraft', 'Vehicle'))
        )
        for flt in filters
    )


def _sweep_op(instruction):
    op = instruction['op']
    if op in _GROUP_SWEEP:
        return True
    if op in _FILTER_SWEEP:
        return _could_hit_creatures(instruction.get('filters', ()))
    if op not in _GROUP_GROW or instruction.get('players') == 'Controller':
        return False
    return (instruction.get('filter', {}).get('relation') != 0 and
        instruction.get('toughness', instruction.get('toughness_per_count', 0)) < 0
    )


def _branch_roles(branch, reflexives):
    roles = set()
    zones = _target_zones(branch)
    battlefield = bool(zones & {'battlefield', 'any'})
    for instruction in branch['program']:
        op = instruction['op']
        if _sweep_op(instruction):
            roles.add('sweeper')
        if op in _MOVE_TARGETS and battlefield:
            roles.add('removal')
        if op in _DAMAGE_TARGETS and battlefield:
            roles.add('removal')
        if op in ('SacrificeGreatestPower', 'ChooseObjects') and (
                op == 'SacrificeGreatestPower' or instruction.get('kind') in ('Sacrifice', 'ExileCreatureAndGraveyard',
                                                                           'ExileCreatureAndGraveyardForPlayer')):
            if instruction.get('players') != 'Controller':
                roles.add('removal')
        if op in _TARGET_GROW | _GROUP_GROW or op == 'GrowByPower':
            power = instruction.get('power', instruction.get('power_per_count', 0))
            toughness = instruction.get('toughness', instruction.get('toughness_per_count', 0))
            if power > 0 or toughness > 0:
                roles.add('pump')
            if toughness < 0 and battlefield and op in _TARGET_GROW:
                roles.add('removal')
        if op in _COUNTERS and instruction.get('kind') == 'PlusOne':
            # A targeted counter on an existing creature is a pump; charge
            # counters and counters on newly created or returning objects are not.
            roles.add('pump')
        if op in ('MultiplyTargetStats', 'GrowEventPowerToughnessDifference'):
            roles.add('pump')
        if op in ('Reflexive', 'MayDiscardNonlandReflexive'):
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
    return (op == 'PutCounters' and instruction.get('subject') == 'Targets'
            and instruction.get('kind') == 'PlusOne' and instruction.get('amount', 0) > 0)


def _pump_rider(instruction):
    return (instruction['op'] in ('GrantKeywords', 'GrantKeywordsUntilNextTurn')
            and instruction.get('subject') == 'Targets'
            and type(instruction.get('keywords')) is int
            and not (instruction['keywords'] & ~_BENEFICIAL_KEYWORDS))


# Exact beneficial stat-grant keywords on the pinned runtime. Restrictions,
# absent dimensions, or newly added keyword bits abstain.
_BENEFICIAL_KEYWORDS = (
    1 | 2 | 4 | 8 | 32 | 64 | 128 | 256 | 512 | 1024 | 4096 | 8192 | 16384 | 32768
)


def _independent_caster_gain(instruction):
    return (instruction['op'] in ('Draw', 'GainLife') and instruction.get('players') == 'Controller'
            and type(instruction.get('amount')) is int and instruction['amount'] > 0)


def _profile(item):
    recipe, branch = _selected(item)
    if branch is None:
        return None
    program = _active_program(recipe, branch, item)
    if not program:
        return None
    if any(_positive_pump(i) for i in program) and all(
        _positive_pump(i) or _pump_rider(i) or _independent_caster_gain(i) for i in program
    ):
        return 'pump', program, branch
    if len(program) != 1:
        return None
    effect = program[0]
    op = effect['op']
    if op in ('Destroy', 'Exile', 'ExileAllTargets'):
        return 'removal', program, branch
    if op == 'Damage' and effect.get('amount', 0) > 0:
        return 'damage', program, branch
    if _target_stats(effect) and effect.get('power', 0) <= 0 and effect.get('toughness', 0) < 0:
        return 'shrink', program, branch
    if _sweep_op(effect) and op in {
        'MoveBattlefield', 'DamageBattlefield', 'GrowCreatures', 'GrowPlayerCreatures',
        'DestroyCreaturesByToughness', 'DestroyAllCreaturesRememberOwned',
    }:
        return 'sweeper', program, branch
    return None


def supported_effect_cast(item):
    """Whether this exact committed spell has a supported diagnostic effect."""
    return _profile(item) is not None


def _live_targets(item, field):
    objects = {obj['id']: obj for obj in field}
    targets = []
    for row in item.get('targets', ()):
        target = row['target']
        obj = objects.get(target.get('Card')) if isinstance(target, Mapping) else None
        if (obj is None or not obj['kinds'] & CREATURE or obj.get('phased_out')
                or obj.get('owner') != obj['controller'] or obj.get('attached_to') is not None):
            return ()
        if row.get('object') != obj.get('reference'):
            return ()
        if any(o.get('attached_to') is not None and o['attached_to'] in (obj['id'], obj['reference']) for o in field):
            return ()
        targets.append(obj)
    return targets


def _destruction_prevented(obj):
    named = (obj.get('counters') or {}).get('named') or ()
    return (obj.get('keywords', 0) & INDESTRUCTIBLE
            or any(kind == 'Shield' and amount > 0 for kind, amount in named))


def _could_have_subtype(obj, subtype):
    granted = obj.get('granted_subtypes') or {}
    added = granted.get('added') or ()
    if (subtype in added or granted.get('chosen') == subtype or granted.get('all_creature_types')
            or granted.get('creature_types')):
        return True
    if obj.get('temporary_copy') or obj.get('copy_recipe') or obj.get('face'):
        return True
    card = _cards_by_name().get(obj.get('card', obj.get('name')))
    if card is None or len(card.faces) != 1:
        return True
    if granted.get('suppress_printed'):
        return False
    printed = f" {card.type_line.partition(' — ')[2].lower()} "
    return f' {subtype.lower()} ' in printed


def _could_match_filter(obj, flt):
    kinds = flt['kinds']
    if flt['relation'] == 0:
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


def _could_hit_enemy(item, effect, field):
    seat = item['controller']
    enemies = [obj for obj in field if obj['controller'] != seat and not obj.get('phased_out')]
    op = effect['op']
    if op in _FILTER_SWEEP:
        filters = effect.get('filters')
        if not filters or effect.get('players') is not None:
            return True
        return any(_could_match_filter(obj, flt) for flt in filters for obj in enemies)
    # All remaining admitted instructions affect creatures or a subset of
    # them. Include every opposing creature when that subset is uncertain.
    return any(obj['kinds'] & CREATURE for obj in enemies)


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


def classify_spell_blunder(raw, item, cast):
    """Confirm a recognized mistake using the native target and public board."""
    from .blunder_rules import _NEGATIVE_BODY, _field_payoff, _text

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
    effects = {'cast'}
    if kind != 'sweeper':
        effects.add('target')
    if kind in ('removal', 'damage', 'shrink') or (
            kind == 'sweeper' and any(o['kinds'] & CREATURE for o in field)):
        effects.add('death')
    if kind == 'damage' or any(i['op'] == 'DamageBattlefield' for i in program):
        effects.add('damage')
    if any(i['op'] == 'Draw' for i in program):
        effects.add('library')
    if any(_field_payoff(obj, effects, seat) for obj in (*before, *field)):
        return None
    targets = item.get('targets', ())
    if kind == 'sweeper':
        effect = program[0]
        opposing_player_target = (effect['op'] == 'GrowPlayerCreatures' and effect.get('players') == 'Targeted'
                                   and len(targets) == 1
                                   and targets[0]['target'] == {'Player': 'P1' if seat == 'P0' else 'P0'})
        forbidden = any(_NEGATIVE_BODY.search(_text(o.get('name')) or '')
                        for o in (*before, *field) if o['kinds'] & CREATURE)
        if (alternate_face or (targets and not opposing_player_target) or forbidden
                or any(_could_hit_enemy(item, effect, side) for side in (before, field))):
            return None
        return dict(kind='empty_creature_sweeper',
                    reason='The sweep could affect no opposing permanent at announcement or commitment.')
    if kind == 'damage' and len(targets) == 1 and targets[0]['target'] == {'Player': seat}:
        if not alternate_face and not item.get('source_keywords'):
            return dict(kind='burn_self', target={'Player': seat}, reason='A direct damage spell targets its caster.')
    creatures = _live_targets(item, field)
    if not creatures or any(_NEGATIVE_BODY.search(_text(obj.get('name')) or '') for obj in creatures):
        return None
    target = dict(targets[0]['target'])
    if kind == 'pump' and all(obj['controller'] != seat for obj in creatures):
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
    if effect['op'] == 'Destroy' and any(_destruction_prevented(obj) for obj in creatures):
        return None
    if kind == 'damage':
        if (item.get('source_keywords') or any(raw.get(key) for key in
                                               ('creature_damage_shields', 'damage_doublers', 'damage_prevention'))
                or any(_destruction_prevented(obj) or
                       obj.get('damage', 0) + effect['amount'] < obj['toughness'] for obj in creatures)):
            return None
    if kind == 'shrink' and any(obj.get('damage', 0) - effect['toughness'] < obj['toughness'] for obj in creatures):
        return None
    return dict(kind='remove_own_creature', target=target, reason='The chosen removal affects only the caster’s creatures.')
