"""Witness duplicate removal and voluntarily invalidated friendly spells."""

from functools import lru_cache

from .blunder_answers import HEXPROOF, INDESTRUCTIBLE, _ref
from .blunder_catalogue import definition, spell_definition
from .blunder_rules import CREATURE, LAND, _field_payoff, _ordinary, pure_effect


_CHANGES = (
    'retarget', 'replacement_choice', 'zone_replacement_choice', 'temporary_controls',
    'delayed_returns', 'delayed_sacrifices', 'death_exile_replacements', 'spell_copies',
    'chosen_source_shields', 'creature_damage_shields',
)
# Schema 227 keyword bits for general, typed and color-specific protection.
_PROTECTION = (1 << 27) | (1 << 28) | (31 << 32) | (1 << 38) | (1 << 46) | (1 << 47)
_SAFE_GRANT = 1 | 2 | 4 | 8 | 32 | 64 | 128 | 256 | 512 | 1024 | 4096 | 8192 | 16384 | 32768


def _single_target_branch(name):
    recipe = spell_definition(name) or {}
    if recipe.get('has_additional_cost') or recipe.get('has_gift'):
        return None
    branch = recipe.get('plain')
    if branch is None:
        return None
    groups = branch['target_groups']
    if (len(groups) == 1 and groups[0]['minimum'] == groups[0]['maximum'] == 1
            and groups[0]['zones'] in (['battlefield'], ['any'])):
        return branch
    return None


def _boost(instruction):
    if instruction.get('subject') != 'Targets':
        return False
    if instruction['op'] == 'Grow':
        return instruction['power'] >= 0 and instruction['toughness'] >= 0
    return (instruction['op'] == 'GrantKeywords' and bool(instruction['keywords'])
            and not instruction['keywords'] & ~_SAFE_GRANT)


def _immediate_benefit(instruction):
    if instruction['op'] == 'Draw':
        return instruction.get('players') == 'Controller' and instruction.get('amount') == 1
    if instruction['op'] == 'CreateTokens' and instruction.get('amount') == 1:
        token = definition(instruction.get('token')) or {}
        return bool({'Clue', 'Treasure'}.intersection(token.get('subtypes', ())))
    return False


def _death_benefit(name, instruction):
    if instruction['op'] != 'DelayTargetEvent' or instruction.get('event') != 'DiesOnce':
        return False
    rules = definition(name) or {}
    trigger = next((t for t in rules.get('triggered', ()) if t['slot'] == instruction.get('ability')), None)
    if not trigger or trigger['target_groups'] or len(trigger['program']) != 1:
        return False
    benefit, = trigger['program']
    return _immediate_benefit(benefit) or (benefit['op'] == 'CreateTokens' and benefit.get('amount', 0) > 0)


@lru_cache(maxsize=None)
def _forms(name):
    branch = _single_target_branch(name)
    if branch is None:
        return False, False, False
    program = branch['program']
    if len(program) == 1 and program[0]['op'] == 'ReturnToHand':
        return True, False, False
    if len(program) >= 2 and all(_boost(step) for step in program[:-1]):
        return False, _immediate_benefit(program[-1]), _death_benefit(name, program[-1])
    return False, False, False


def supported_stack_cast(item):
    """A targeted spell newly recognized by the stack rules."""
    return _ordinary(item, item.get('controller')) and any(_forms((item.get('source') or {}).get('card')))


def _name(item):
    return (item.get('source') or {}).get('card')


def _bound(item):
    targets = item.get('targets', ())
    if len(targets) != 1:
        return None
    ref = _ref(targets[0].get('object'))
    if ref is not None and targets[0].get('target') == {'Card': ref[0]}:
        return ref
    return None


def _object(raw, ref):
    return next((obj for obj in raw['objects'] if obj['id'] == ref[0]), None)


def _creature(raw, ref):
    obj = _object(raw, ref)
    if (obj and _ref(obj.get('reference')) == ref and obj.get('zone') == 'Battlefield'
            and obj.get('kinds', 0) & CREATURE and not obj.get('token') and not obj.get('phased_out')):
        return obj
    return None


def _removal_zone(name, obj):
    effect = pure_effect(name)
    branch = _single_target_branch(name)
    if not effect or not branch or obj.get('keywords', 0) & HEXPROOF:
        return None
    op = effect['op']
    selector = branch['target_groups'][0].get('selector') or {}
    if selector.get('kind') == 'Object':
        if (selector['zone'] != 'battlefield' or selector['other'] or selector['tapped']
                or selector['min_mana'] != 0 or selector['max_mana'] != 2**32 - 1
                or (selector['kinds'] and not obj['kinds'] & selector['kinds'])
                or (selector['nonland'] and obj['kinds'] & LAND)):
            return None
    elif selector.get('kind') not in ('Creature', 'Any', 'CreatureOrVehicle'):
        return None
    if op == 'Exile':
        return 'Exile'
    if obj.get('keywords', 0) & INDESTRUCTIBLE:
        return None
    toughness, damage = obj.get('toughness', 0), obj.get('damage', 0)
    counters = (obj.get('counters') or {}).get('named') or ()
    if any(kind == 'Shield' and count > 0 for kind, count in counters):
        return None
    reduction = 0
    if op == 'Damage':
        reduction = effect['amount']
    elif op == 'Grow' and effect.get('subject') == 'Targets' and effect['power'] <= 0:
        reduction = -effect['toughness']
    if op == 'Destroy' or (reduction > 0 and 0 < toughness <= damage + reduction):
        return 'Graveyard'
    return None


def _quiet(raw, seat):
    if any(raw.get(key) for key in _CHANGES):
        return False
    events = {'cast', 'target', 'death', 'damage', 'library'}
    return all(obj.get('controller') in ('P0', 'P1') and not _field_payoff(obj, events, seat)
               for obj in raw['objects'] if obj.get('zone') == 'Battlefield')


def _target_moves(raw, watch):
    ref = watch['ref']
    obj = _object(raw, ref)
    zone = watch['zone']
    if obj is None:
        # Returning an opposing nontoken card hides it from this viewer.
        return zone == 'Hand' and watch['owner'] != raw.get('viewer')
    return obj.get('zone') == zone and _ref(obj.get('reference')) == (ref[0], ref[1] + 1)


def _original(raw, seat):
    if len(raw['stack']) != 1:
        return None
    first = raw['stack'][0]
    if first.get('controller') != seat or not _ordinary(first, seat):
        return None
    ref = _bound(first)
    if ref is None:
        return None
    obj = _creature(raw, ref)
    if (not obj or obj.get('owner') != obj.get('controller')
            or not (_removal_zone(_name(first), obj) or any(_forms(_name(first))))
            or obj.get('keywords', 0) & _PROTECTION or not _quiet(raw, seat)):
        return None
    return first, ref, obj


@lru_cache(maxsize=None)
def _outlet(name, slot):
    rules = definition(name) or {}
    ability = next((a for a in rules.get('activated', ()) if a['slot'] == slot), None)
    if not ability or ability['origin'] != 'Battlefield' or ability['guard'] != 'Always':
        return False
    cost = ability['cost']
    additional = cost.get('additional') or {}
    if (additional.get('kind') != 'Sacrifice' or not additional.get('kinds', 0) & CREATURE
            or any(cost.get(key) for key in ('tap', 'sacrifice', 'exile_self', 'discard', 'life', 'remove', 'loyalty'))):
        return False
    program = ability['program']
    if len(program) != 1:
        return False
    effect, = program
    return (effect['op'] == 'Surveil' and effect.get('amount') == 1
            or effect['op'] == 'Draw' and effect.get('players') == 'Controller' and effect.get('amount') == 1
            or effect['op'] == 'PutCounters' and effect.get('kind') == 'PlusOne' and effect.get('amount') == 1)


class StackBlunders:
    """One observer per game. Confirm the spells leave the stack in order."""

    def __init__(self):
        self.announcement = None
        self.activation = None
        self.watch = None
        self.last_pass = False

    def commit(self, raw, item, cast, seq):
        notice = self.announcement
        if notice is None or notice['seq'] != cast['seq'] or len(raw['stack']) != 2:
            return
        first, second = raw['stack']
        if not _ordinary(item, cast['seat']) or second['id'] != item['id'] or first['id'] != notice['first']:
            return
        ref = notice['ref']
        if _bound(first) != ref or _bound(second) != ref:
            return
        obj = _creature(raw, ref)
        seat = cast['seat']
        if (not obj or obj.get('owner') != notice['owner']
                or obj.get('keywords', 0) & _PROTECTION or not _quiet(raw, seat)):
            return
        first_name = _name(first)
        first_zone = _removal_zone(first_name, obj)
        if obj.get('controller') != seat and first_zone and first_zone == notice['first_zone'] == _removal_zone(cast['card'], obj):
            kind = 'duplicate_removal'
            zone = first_zone
            reason = 'Two of the same player’s removal spells targeted the same creature. The second removed it, and the first lost its only target.'
        elif _forms(cast['card'])[0] and (
            (obj.get('controller') != seat and first_zone and first_zone == notice['first_zone'])
            or (obj.get('controller') == seat and _forms(first_name)[1])
        ):
            kind = 'fizzle_own_spell'
            zone = 'Hand'
            reason = 'Returning the creature to hand removed the only target of the caster’s own spell.'
        else:
            return
        event = dict(kind=kind, seat=seat, card=cast['card'], target={'Card': ref[0]},
                     target_card=obj['name'], original_spell=first_name, original_stack_id=first['id'],
                     turn=cast['turn'], step=cast['step'], seq=cast['seq'], commit_seq=seq,
                     stack_id=item['id'], reason=reason)
        self.watch = dict(event=event, ref=ref, owner=obj['owner'], zone=zone,
                          ids=(first['id'], second['id']), check_top=True)

    def _watch_result(self, raw, seq):
        watch = self.watch
        if watch is None:
            return []
        ids = tuple(item['id'] for item in raw['stack'])
        event = watch['event']
        if raw['turn'] != event['turn'] or any(raw.get(key) for key in _CHANGES):
            self.watch = None
            return []
        if ids == watch['ids']:
            if (ids and _bound(raw['stack'][0]) != watch['ref']
                    or watch.get('check_top') and _bound(raw['stack'][-1]) != watch['ref']):
                self.watch = None
            return []
        self.watch = None
        if ids != watch['ids'][:-1] or not self.last_pass or not _target_moves(raw, watch):
            return []
        if ids:
            watch['ids'] = ids
            watch['check_top'] = False
            self.watch = watch
            return []
        return [dict(event, evidence_seq=seq)]

    def _sacrifice(self, raw, seq, seat, action):
        # During a supported voluntary activation, waiting for the original
        # spell to resolve preserves its rider before paying the same cost.
        origin = raw.get('announcing') or raw.get('resolving') or {}
        origin_ref = _ref((origin.get('source') or {}).get('object'))
        if (self.activation is None or self.activation['ref'] != origin_ref
                or origin.get('controller') != seat or origin.get('is_copy')
                or origin.get('borrowed_slot') is not None
                or origin.get('kind') != {'ActivatedAbility': {'ability': self.activation['slot']}}
                or not _outlet(_name(origin), self.activation['slot'])):
            return
        original = _original(raw, seat)
        if original is None:
            return
        first, ref, obj = original
        _, cantrip, death_rider = _forms(_name(first))
        if (obj.get('controller') != seat or ref != _ref(action.get('object')) or not (cantrip or death_rider)
                or raw.get('active') != seat or raw.get('step') not in ('Main1', 'Main2')
                or not raw['players'][int(seat[1])].get('library_count')):
            return
        event = dict(kind='fizzle_own_spell', seat=seat, card=_name(origin), target={'Card': ref[0]},
                     target_card=obj['name'], original_spell=_name(first), original_stack_id=first['id'],
                     turn=raw['turn'], step=raw['step'], seq=self.activation['seq'],
                     reason='Sacrificing the creature before the caster’s own spell resolved invalidated its only target and lost its rider.')
        self.watch = dict(event=event, ref=ref, owner=obj['owner'], zone='Graveyard', ids=(first['id'],),
                          activation_ref=origin_ref)

    def advance(self, raw, seq, source, actions):
        if self.watch and self.watch.get('activation_ref') is not None:
            first_id, = self.watch['ids']
            ids = tuple(item['id'] for item in raw['stack'])
            activation = raw['stack'][-1] if len(ids) == 2 else raw.get('announcing') or {}
            ref = _ref((activation.get('source') or {}).get('object'))
            if not ids or ids[0] != first_id or len(ids) > 2 or ref != self.watch['activation_ref']:
                self.watch = None
            elif len(ids) == 2 and _target_moves(raw, self.watch):
                self.watch['ids'] = ids
                self.watch['event']['commit_seq'] = seq
                self.watch.pop('activation_ref')
            elif len(ids) == 2:
                self.watch = None
        events = self._watch_result(raw, seq)
        if source == 'policy' and len(actions) == 1 and len(raw['stack']) == 1:
            action, = actions
            seat = raw.get('actor')
            if action.get('kind') in ('Cast', 'AnnounceCast'):
                original = _original(raw, seat)
                self.announcement = None
                if original:
                    first, ref, obj = original
                    self.announcement = dict(seq=seq, first=first['id'], ref=ref, owner=obj['owner'],
                                             first_zone=_removal_zone(_name(first), obj))
            elif action.get('kind') == 'AnnounceActivate' and type(action.get('ability')) is int:
                slot = action['ability']
                ref = next((_ref(obj.get('reference')) for obj in raw['objects'] if obj['id'] == action['card']
                            and obj.get('zone') == 'Battlefield' and not obj.get('abilities')
                            and not obj.get('copy_recipe') and not obj.get('temporary_copy')
                            and _outlet(obj.get('card') or obj.get('name'), slot)), None)
                self.activation = dict(ref=ref, seq=seq, slot=slot) if ref else None
        if self.activation and len(raw['stack']) == 1:
            for action in actions:
                if action.get('kind') in ('Sacrifice', 'ChooseAdditionalCost'):
                    self._sacrifice(raw, seq, raw.get('actor'), action)
        self.last_pass = bool(actions) and all(action.get('kind') == 'Pass' for action in actions)
        return events
