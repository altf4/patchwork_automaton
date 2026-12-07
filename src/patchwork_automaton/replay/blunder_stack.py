"""Witness duplicate removal and voluntarily invalidated friendly spells."""

from functools import lru_cache
import re

from .blunder_answers import HEXPROOF, INDESTRUCTIBLE, _ref
from .blunder_rules import CREATURE, LAND, _catalogue, _field_payoff, _ordinary, _source_rule, _text


_BOUNCE = re.compile(
    r"return target (?:creature(?: or vehicle)?|nonland permanent|permanent) "
    r"to its owner's hand\.(?: harmonize (?:\{[0-9wubrg]+\})+)?"
)
_CANTRIP = re.compile(
    r"target creature(?: you control)? (?:gets \+[0-9]+/\+[0-9]+(?: and gains [a-z ]+)? "
    r"until end of turn|gains [a-z ]+ until end of turn|can't be blocked this turn)\."
    r" (?:draw a card|create a (?:treasure|clue) token)\."
)
_SACRIFICE_BENEFIT = re.compile(
    r"target creature(?: you control)? gets \+\d+/\+0(?: and gains haste)? until end of turn\. "
    r"when (?:that creature dies|it dies under your control) this turn, "
    r"(?:you draw a card|draw two cards|create a [^.]+ token)\."
)
_SACRIFICE_OUTLET = re.compile(
    r"(?:(?:\{[0-9wubrg]+\})+, )?sacrifice (?:another |a )creature(?: or artifact)?: "
    r"(?:draw a card|surveil 1|put a \+1/\+1 counter on [^.]+)\."
)
_DIRECT_REMOVAL = re.compile(
    r"(?:destroy|exile) target (?:creature(?: or (?:artifact|enchantment|planeswalker|vehicle))?|"
    r"(?:artifact|enchantment|planeswalker|vehicle) or creature|nonland permanent|permanent)"
    r"(?: an opponent controls)?\.(?: it can't be regenerated\.)?"
)
_CHANGES = (
    'retarget', 'replacement_choice', 'zone_replacement_choice', 'temporary_controls',
    'delayed_returns', 'delayed_sacrifices', 'death_exile_replacements', 'spell_copies',
    'chosen_source_shields', 'creature_damage_shields',
)
# Schema 227 keyword bits for general, typed and color-specific protection.
_PROTECTION = (1 << 27) | (1 << 28) | (31 << 32) | (1 << 38) | (1 << 46) | (1 << 47)


@lru_cache(maxsize=None)
def _forms(name):
    card = _catalogue().get(name)
    if not card or not {'Instant', 'Sorcery'}.intersection(card.type_line.split(' — ')[0].split()):
        return False, False, False
    text = ' '.join((_text(name) or '').split())
    return bool(_BOUNCE.fullmatch(text)), bool(_CANTRIP.fullmatch(text)), bool(_SACRIFICE_BENEFIT.fullmatch(text))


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
    rule = _source_rule(name)
    if not rule or rule[0] not in ('remove', 'burn', 'shrink') or obj.get('keywords', 0) & HEXPROOF:
        return None
    if rule[0] == 'remove':
        text = ' '.join((_text(name) or '').split())
        if (not _DIRECT_REMOVAL.fullmatch(text)
                or ('nonland permanent' in text and obj['kinds'] & LAND)):
            return None
        if text.startswith('exile target '):
            return 'Exile'
    if obj.get('keywords', 0) & INDESTRUCTIBLE:
        return None
    toughness, damage = obj.get('toughness', 0), obj.get('damage', 0)
    if rule[0] == 'remove' or (rule[0] in ('burn', 'shrink') and 0 < toughness <= damage + rule[1][-1]):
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
    if ref is None or not (_source_rule(_name(first)) or any(_forms(_name(first)))):
        return None
    obj = _creature(raw, ref)
    if (not obj or obj.get('owner') != obj.get('controller')
            or obj.get('keywords', 0) & _PROTECTION or not _quiet(raw, seat)):
        return None
    return first, ref, obj


@lru_cache(maxsize=None)
def _outlet(name):
    abilities = [line for line in (_text(name) or '').splitlines() if ': ' in line]
    return len(abilities) == 1 and _SACRIFICE_OUTLET.fullmatch(abilities[0]) is not None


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
                or origin.get('kind') != {'ActivatedAbility': {'ability': 0}}
                or not _outlet(_name(origin))):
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
            elif action.get('kind') == 'AnnounceActivate' and action.get('ability') == 0:
                ref = next((_ref(obj.get('reference')) for obj in raw['objects'] if obj['id'] == action['card']
                            and obj.get('zone') == 'Battlefield' and _outlet(obj.get('name'))), None)
                self.activation = dict(ref=ref, seq=seq) if ref else None
        if self.activation and len(raw['stack']) == 1:
            for action in actions:
                if action.get('kind') in ('Sacrifice', 'ChooseAdditionalCost'):
                    self._sacrifice(raw, seq, raw.get('actor'), action)
        self.last_pass = bool(actions) and all(action.get('kind') == 'Pass' for action in actions)
        return events
