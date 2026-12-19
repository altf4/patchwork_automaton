"""Causal Arena protocol decisions projected into the Hartford policy graph.

No card, phase, turn or simulator-implementation eligibility gate is used.
Offered choices come from the server request, never from the demonstrated label.
Compound responses are teacher-forced sequences, with a set-valued target for
unordered selections. Source gaps and UI-only messages have explicit receipts.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import json
from types import SimpleNamespace

from ..backends.rustmage import OBSERVATION_SCHEMA
from ..core import Handle, Response
from ..neural.rustmage_observation import learning_observation
from ..neural.rustmage_features import STEPS
from .hartford_native_context import canonical_context
from .arena_state import counters_for, live_keywords, stack_packets, ability_identity, source_identity
from .choice_semantics import arena_counter_semantics, arena_mode_semantics, announcing_source_name

VERSION = 'arena-hartford-projection-v4'
COLORS = ('White', 'Blue', 'Black', 'Red', 'Green', 'Colorless')
TYPES = ('Creature', 'Land', 'Sorcery', 'Instant', 'Artifact', 'Enchantment',
         'Planeswalker', 'Kindred', 'Battle')
PLAYERS = {1: 'P0', 2: 'P1'}
FINISH = object()


class SourceGap(ValueError):
    """An offered domain/label cannot be recovered from the recorded source."""


def key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def number(obj, name):
    value = obj.get(name)
    return value.get('value', 0) if isinstance(value, dict) else value


def bits(values, prefix, vocabulary):
    values = {v.removeprefix(prefix) for v in values}
    return sum(1 << i for i, item in enumerate(vocabulary) if item in values)


def mana(units):
    result = [0] * 6
    for unit in units or ():
        color = unit.get('color', '').removeprefix('ManaColor_')
        if color in COLORS:
            result[COLORS.index(color)] += unit.get('count', 0)
    return result


def target(identifier):
    return {'Player': PLAYERS[identifier]} if identifier in PLAYERS else {'Card': identifier}


def prompt_source(prompt):
    """Only server-supplied source references, before seeing the response."""
    for value in prompt.values():
        if isinstance(value, dict) and value.get('sourceId'):
            return value['sourceId']
    for p in prompt.get('prompt', {}).get('parameters', ()):
        if p.get('parameterName') == 'CardId' and p.get('numberValue'):
            return p['numberValue']
    return None


def observation_raw(observation, row, prompt, mapping):
    seat = row['seat']
    if seat not in PLAYERS:
        raise SourceGap('unknown_recording_seat')
    zones = {z['zoneId']: z for z in observation.get('zones', ())}
    raw_objects = observation.get('gameObjects', ())
    native_objects = {obj['instanceId']: obj for obj in raw_objects}
    counters, counter_sources = counters_for(observation, native_objects)
    player_counters, _ = counters_for(observation, {p['systemSeatNumber']:p for p in observation.get('players', ())})
    objects = []
    for item in raw_objects:
        zone = item.get('_native_zone') or zones.get(item.get('zoneId'), {}).get('type', '').removeprefix('ZoneType_')
        ability = item.get('type') == 'GameObjectType_Ability'
        name = source_identity(item, native_objects, mapping)
        # The native archive already redacts concealed identities. Do not recover
        # them from ability/group IDs or from post-response observations.
        facedown = bool(item.get('isFacedown') and not item.get('grpId'))
        if facedown:
            name = None
        flags = {'zone.sideboard': zone == 'Sideboard', 'face_down': facedown,
                 'token': item.get('type') == 'GameObjectType_Token',
                 'ability': item.get('type') in ('GameObjectType_Ability', 'GameObjectType_Emblem'),
                 'controller_unknown': item.get('controllerSeatId') not in PLAYERS}
        controller = PLAYERS.get(item.get('controllerSeatId'), PLAYERS[seat])
        keywords, known_keywords = live_keywords(item)
        flags['keywords_unknown'] = not known_keywords
        flags['counters_unknown'] = not observation.get('stateComplete', False)
        objects.append(dict(id=item['instanceId'], card=name, name=name or '',
            zone=zone, controller=controller, kinds=bits(item.get('cardTypes', ()), 'CardType_', TYPES),
            colors=bits(item.get('color', ()), 'CardColor_', COLORS),
            keywords=keywords, _keyword_known_mask=known_keywords,
            power=number(item, 'power'), toughness=number(item, 'toughness'),
            damage=number(item, 'damage'), tapped=bool(item.get('isTapped')),
            summoning_sick=bool(item.get('hasSummoningSickness')),
            attacking=bool(item.get('attackState') and not item['attackState'].endswith('_None')),
            counters=counters[item['instanceId']],
            _arena_counter_sources=counter_sources[item['instanceId']],
            _arena_unique_abilities=deepcopy(item.get('uniqueAbilities')),
            faceDown=facedown, _native_flags=flags))
    by_id = {o['id']: o for o in objects}
    players = []
    by_seat = {p['systemSeatNumber']: p for p in observation.get('players', ())}
    for s in (1, 2):
        player = by_seat.get(s, {})
        counts = {z['type']: z.get('objectCount') for z in zones.values() if z.get('ownerSeatId') == s}
        players.append(dict(life=player.get('lifeTotal'), hand_count=counts.get('ZoneType_Hand'),
                            library_count=counts.get('ZoneType_Library'),
                            poison_counters=player_counters.get(s,{}).get('poison',
                                player.get('poisonCount', player.get('poisonCounters', 0 if observation.get('stateComplete') else None))),
                            counters=player_counters.get(s,{}),
                            _native_flags=dict(counters_unknown=not observation.get('stateComplete',False)),
                            mana=mana(player.get('manaPool')) if player else [None]*6))
    turn = observation.get('turnInfo', {})
    step = turn.get('step', '').removeprefix('Step_')
    if step not in STEPS:
        step = turn.get('phase', '').removeprefix('Phase_')
    known_step = step in STEPS
    stack = stack_packets(observation, native_objects, mapping)
    blocks = []
    for item in raw_objects:
        for info in item.get('blockInfo', ()) if isinstance(item.get('blockInfo'), list) else [item.get('blockInfo') or {}]:
            for attacker in info.get('attackerIds', ()):
                blocks.append((item['instanceId'], attacker))
    raw = dict(schema=OBSERVATION_SCHEMA, revision=row['index'], actor=PLAYERS[seat],
               viewer=PLAYERS[seat], active=PLAYERS.get(turn.get('activePlayer'), PLAYERS[seat]),
               decision='priority', turn=turn.get('turnNumber'), step=step if known_step else 'Pregame',
               players=players, objects=objects, stack=stack, waiting_triggers=[], blocks=blocks,
               outcome=None, actions=[], _unknown_step=not known_step,
               _native_context=dict(state_complete=bool(observation.get('stateComplete')),
                                    state_partial=not observation.get('stateComplete'),
                                    stack_targets_unknown=any(not packet['targets_known'] for packet in stack)))
    source = prompt_source(prompt)
    if source in by_id:
        raw['announcing'] = dict(card=source, source_card=by_id[source]['card'])
    return raw


def ensure_object(raw, identifier, *, name=None, zone='', selected=False):
    if identifier is None or identifier in PLAYERS:
        return
    if not any(o['id'] == identifier for o in raw['objects']):
        raw['objects'].append(dict(id=identifier, name=name or '', card=name, zone=zone,
            controller=raw['actor'], power=None, toughness=None, damage=None,
            _native_flags=dict(controller_unknown=True, selected=selected, **{'zone.deck': zone == 'Deck',
                                                                           'zone.sideboard': zone == 'Sideboard'})))
        raw['_native_context']['state_partial'] = True


@dataclass
class Atomic:
    raw: dict
    actions: list
    positives: tuple
    context: dict = field(default_factory=dict)
    extras: list = field(default_factory=list)
    weight: float = 1.

    def encode(self, encoder):
        raw = dict(self.raw, actions=self.actions)
        match = SimpleNamespace(session='arena', handle=Handle('rustmage', 'game', 'arena'),
                                _raw=lambda viewer: raw)
        obs = learning_observation(match, raw['actor'])
        choices = tuple((Response(f'action:{i}'), action) for i,action in enumerate(self.actions))
        encoded = encoder.encode(obs, choices=choices, context_extra=self.context,
                                 local_extra=self.extras or None)
        record = encoded.arrays['_compact']
        record.action = self.positives[0]
        record.kind = encoder.actions.index(self.actions[record.action]['kind'])
        return record


@dataclass
class Projection:
    status: str
    decisions: list = field(default_factory=list)
    detail: str = ''


class Projector:
    def __init__(self, mapping):
        self.mapping = mapping

    def convert(self, row, observation, prompt):
        typ = row['response_type'].removeprefix('ClientMessageType_')
        if row.get('administrative'):
            return Projection('administrative', detail=typ)
        if row.get('server_rejected'):
            return Projection('server_rejected', detail=typ)
        if row.get('server_rewound'):
            return Projection('server_rewound', detail=typ)
        if row['response'] is None:
            return Projection('source_gap', detail='unreadable_response')
        # These actions do not have a recorded alternative-choice domain. They
        # remain in the native data/ledger; treating them as only-positive
        # gameplay examples would teach unconditional concession/cancellation.
        if typ in ('ConcedeReq', 'UndoReq', 'CancelActionReq', 'EnterSideboardingReq'):
            return Projection('protocol_component', detail=typ)
        prompt = prompt or {}
        self.raw = observation_raw(observation, row, prompt, self.mapping)
        self.observation, self.prompt = observation, prompt
        self.by_native = {o['instanceId']: o for o in observation.get('gameObjects', ())}
        self.atoms = []
        try:
            handler = getattr(self, 'do_' + typ, None)
            if handler is None:
                raise NotImplementedError(typ)
            handler(row['response'])
        except SourceGap as error:
            return Projection('source_gap', detail=str(error))
        if not self.atoms:
            return Projection('protocol_component', detail=typ)
        # One original response has unit weight regardless of compound length.
        for atom in self.atoms:
            atom.weight = 1 / len(self.atoms)
        return Projection('projected', self.atoms)

    def emit(self, decision, actions, positives, *, context=None, extras=None):
        actions = [dict(action) for action in actions]
        for action in actions:
            for name in ('object', 'source', 'equipment', 'grantor', 'sacrifice'):
                if type(action.get(name)) is int:
                    action[name] = {'card': action[name]}
        positives = tuple(sorted(set(positives)))
        if not actions or not positives or min(positives) < 0 or max(positives) >= len(actions):
            raise SourceGap('response_not_in_recorded_offers')
        raw = deepcopy(self.raw)
        raw['decision'] = decision
        self.atoms.append(Atomic(raw, actions, positives, canonical_context(decision, context), extras or []))

    def source(self, identifier):
        ensure_object(self.raw, identifier)
        by_id = {o['id']: o for o in self.raw['objects']}
        if identifier in by_id:
            self.raw['announcing'] = dict(card=identifier, source_card=by_id[identifier].get('card'))

    def selection(self, pool, selected, action, *, decision='effect_choice', finish=None,
                  minimum=0, maximum=None, ordered=False, context=None, extras=None,
                  repeats=False, mark_selected=False, exclusive=None, selection_weights=None,
                  bounds_are_weighted=False, minimum_weight=-2**31, maximum_weight=2**31-1):
        pool, selected = list(pool), list(selected)
        maximum = len(pool) if maximum is None else maximum
        weights=dict(zip(pool,selection_weights,strict=True)) if selection_weights is not None else {i:1 for i in pool}
        if any(i not in pool for i in selected):
            raise SourceGap('selection_outside_recorded_pool')
        total=sum(weights[i] for i in selected)
        size=total if bounds_are_weighted else len(selected)
        if size < minimum or size > maximum or not minimum_weight<=total<=maximum_weight:
            raise SourceGap('selection_outside_recorded_bounds')
        prefix = []
        while selected or (finish is not None and (sum(weights[i] for i in prefix) if bounds_are_weighted else len(prefix)) < maximum):
            if repeats:
                choices = list(dict.fromkeys(pool))
            elif exclusive is not None:
                choices = [i for i in pool if exclusive(i) not in {exclusive(p) for p in prefix}]
            else:
                remaining = list(pool)
                for item in prefix:
                    if item in remaining:remaining.remove(item)
                choices = list(dict.fromkeys(remaining))
            used=sum(weights[i] for i in prefix)
            choices=[i for i in choices if (used+weights[i] if bounds_are_weighted else len(prefix)+1)<=maximum
                     and used+weights[i]<=maximum_weight]
            acts = [action(i) for i in choices]
            side = [extras(i) if extras else {} for i in choices]
            can_finish = finish is not None and (used if bounds_are_weighted else len(prefix))>=minimum and used>=minimum_weight
            if can_finish:
                acts.append(finish); side.append(dict(finish=True))
            labels = [choices.index(i) for i in (selected[:1] if ordered else selected)] if selected else [len(acts)-1]
            self.emit(decision, acts, labels, context=dict(context or {}, minimum=minimum,
                       maximum=maximum, selected_count=len(prefix)), extras=side)
            if not selected:
                break
            chosen = selected.pop(0); prefix.append(chosen)
            if mark_selected:
                for obj in self.raw['objects']:
                    if obj['id'] == chosen:
                        obj.setdefault('_native_flags', {})['selected'] = True

    def numeric(self, lo, hi, chosen, *, action='ChooseX', field='value', decision='x', step=1):
        if not all(type(v) is int for v in (lo, hi, chosen, step)) or step <= 0 or not lo <= chosen <= hi or (chosen-lo) % step:
            raise SourceGap('numeric_response_outside_recorded_domain')
        if (hi-lo)//step <= 128:
            values = list(range(lo, hi+1, step))
            self.emit(decision, [dict(kind=action, **{field:v}) for v in values], [values.index(chosen)])
            return
        # Fixed-width radix-10 traversal of the *entire* inclusive domain.
        # Prefix is previous selections only; no value-dependent candidate cap.
        maximum, value = (hi-lo)//step, (chosen-lo)//step
        digits = len(str(maximum)); prefix = 0
        for position in range(digits):
            place = 10 ** (digits-position-1)
            choices = [d for d in range(10) if (prefix*10+d)*place <= maximum]
            digit = (value//place) % 10
            self.emit(decision, [dict(kind=action, **{field:d}) for d in choices], [choices.index(digit)],
                      context=dict(number_digit=True, minimum=lo, maximum=hi, prefix=prefix,
                                   remaining_digits=digits-position, position=position),
                      extras=[dict(digit=d, ordinal=d) for d in choices])
            prefix = prefix*10+digit

    def do_MulliganResp(self, response):
        selected = response['mulliganResp']['decision']
        values = ['MulliganOption_AcceptHand', 'MulliganOption_Mulligan']
        self.emit('mulligan', [dict(kind='Keep'), dict(kind='Mulligan')], [values.index(selected)])

    def do_ChooseStartingPlayerResp(self, response):
        pool = self.prompt.get('chooseStartingPlayerReq', {}).get('systemSeatIds', [])
        chosen = response['chooseStartingPlayerResp']['systemSeatId']
        if chosen not in pool:
            raise SourceGap('starting_player_pool_missing')
        self.emit('effect_choice', [dict(kind='ChooseTarget', target=target(i)) for i in pool],
                  [pool.index(chosen)], context=dict(starting_player=True))

    def offered_actions(self):
        values = self.prompt.get('actionsAvailableReq', {}).get('actions')
        if values is None:
            values = self.prompt.get('payCostsReq', {}).get('paymentActions', {}).get('actions')
        if values is None:
            values = [a['action'] for a in self.observation.get('actions', ())
                      if PLAYERS.get(a.get('seatId')) == self.raw['actor']]
        return list(values or ())

    @staticmethod
    def offer_key(offer):
        # Cosmetic highlight/autotap suggestions are not the selected action.
        return tuple(offer.get(k) for k in ('actionType', 'instanceId', 'abilityGrpId', 'alternativeGrpId'))

    def offer_action(self, offer, offers):
        typ = offer['actionType'].removeprefix('ActionType_')
        instance = offer.get('instanceId')
        ensure_object(self.raw, instance)
        aliases = dict(Pass='Pass', Play='PlayLand', Cast='AnnounceCast',
                       CastAdventure='AnnounceAdventure', CastOmen='AnnounceOmen', CastMDFC='AnnounceBack',
                       CastLeft='AnnounceCast', CastRight='AnnounceCast', CastLeftRoom='AnnounceCast',
                       CastRightRoom='AnnounceCast', OpeningHandAction='BeginOnBattlefield')
        if typ in aliases:
            kind = aliases[typ]
            field = 'object' if kind == 'BeginOnBattlefield' else 'card'
            return dict(kind=kind, **({field:instance} if kind != 'Pass' else {}))
        if typ in ('Activate_Mana', 'FloatMana', 'Make_Payment'):
            # Preserve the offered ability even on lands: a shockland can have
            # two distinct intrinsic mana abilities. Missing production is
            # unknown, not an assertion that the ability produces zero mana.
            options = offer.get('manaPaymentOptions') or ()
            units = options[0].get('mana') if len(options) == 1 else None
            known = (bool(units) and all(unit.get('color', '').removeprefix('ManaColor_') in COLORS
                     and type(unit.get('count')) is int and unit['count'] >= 0 for unit in units))
            return dict(kind='AnnounceMana', card=instance,
                        ability=ability_identity(offer, self.by_native.get(instance)),
                        counter_payment={}, production=mana(units) if known else [None] * 6)
        if typ in ('Activate', 'Special', 'Special_TurnFaceUp'):
            return dict(kind='AnnounceActivate', card=instance,
                        ability=ability_identity(offer, self.by_native.get(instance)), counter_payment={})
        raise NotImplementedError('Arena action ' + typ)

    def do_PerformActionResp(self, response):
        offers = self.offered_actions()
        selected = response.get('performActionResp', {}).get('actions', [])
        if not offers or not selected:
            raise SourceGap('priority_offers_missing')
        for chosen in selected:
            # State summaries omit some UI metadata. Match mandatory identity,
            # then require matching ability if both sides specify it.
            matches = [i for i,o in enumerate(offers) if o.get('actionType') == chosen.get('actionType')
                       and o.get('instanceId') == chosen.get('instanceId')
                       and all(o.get(k) is None or chosen.get(k) is None or o[k] == chosen[k]
                               for k in ('abilityGrpId','alternativeGrpId','uniqueAbilityId'))]
            actions = [self.offer_action(o, offers) for o in offers]
            extras = []
            for o in offers:
                same = [v for v in offers if v.get('instanceId') == o.get('instanceId') and v.get('actionType') == o.get('actionType')]
                extras.append(dict(ordinal=same.index(o) if len(same)>1 else None))
            self.emit('pay_costs' if 'payCostsReq' in self.prompt else 'priority', actions, matches, extras=extras)
            # A batched list is ordered; subsequent actions see only this prefix.
            if len(selected)>1:
                for obj in self.raw['objects']:
                    if obj['id'] == chosen.get('instanceId'):
                        obj.setdefault('_native_flags', {})['selected'] = True

    def attack_pool(self):
        request = self.prompt.get('declareAttackersReq', {})
        result = []
        for item in request.get('qualifiedAttackers', request.get('attackers', [])):
            source = item['attackerInstanceId']; ensure_object(self.raw, source)
            for recipient in item.get('legalDamageRecipients', []):
                defender = recipient.get('playerSystemSeatId', recipient.get('planeswalkerInstanceId', recipient.get('battleInstanceId')))
                if defender is not None:
                    result.append((source, defender))
        return request, result

    @staticmethod
    def attack_action(pair):
        source, defender = pair
        return dict(kind='Attack', card=source) if defender in PLAYERS else dict(kind='AttackPlaneswalker', card=source, defender={'card':defender})

    def do_DeclareAttackersResp(self, response):
        req, pool = self.attack_pool(); body = response['declareAttackersResp']
        if not pool:
            raise SourceGap('attackers_offer_missing')
        selected = []
        current={a['attackerInstanceId']:a.get('selectedDamageRecipient') for a in req.get('attackers',[])
                 if a.get('selectedDamageRecipient')}
        if body.get('autoDeclare'):
            recipient = body.get('autoDeclareDamageRecipient', {})
            defender = recipient.get('playerSystemSeatId', recipient.get('planeswalkerInstanceId'))
            selected = [v for v in pool if v[1] == defender]
        else:
            for item in body.get('selectedAttackers', body.get('attackers', [])):
                recipient = item.get('selectedDamageRecipient', item.get('damageRecipient', {}))
                if not recipient and item['attackerInstanceId'] in current:
                    # An omitted recipient on an already-selected attacker is
                    # an explicit UI deselection, not an ambiguous new attack.
                    acts=[self.attack_action(v) for v in pool]
                    labels=[i for i,v in enumerate(pool) if v[0]==item['attackerInstanceId']]
                    self.emit('attackers',acts,labels,extras=[dict(undo=v[0] in current) for v in pool])
                    current.pop(item['attackerInstanceId']);continue
                defender = recipient.get('playerSystemSeatId', recipient.get('planeswalkerInstanceId', recipient.get('battleInstanceId')))
                choices = [v for v in pool if v[0] == item['attackerInstanceId'] and (defender is None or v[1] == defender)]
                if len(choices) != 1:
                    raise SourceGap('ambiguous_attack_recipient')
                selected.extend(choices)
        if not selected:return
        self.selection(pool, selected, self.attack_action, decision='attackers', finish=dict(kind='FinishAttackers'), maximum=len({s for s,d in pool}),exclusive=lambda p:p[0])

    def do_SubmitAttackersReq(self, response):
        req, pool = self.attack_pool()
        selected = {a['attackerInstanceId'] for a in req.get('attackers',[]) if a.get('selectedDamageRecipient')}
        remaining = [v for v in pool if v[0] not in selected]
        self.emit('attackers', [self.attack_action(v) for v in remaining] + [dict(kind='FinishAttackers')], [len(remaining)])

    def block_pool(self):
        request = self.prompt.get('declareBlockersReq', {})
        pool = []
        for item in request.get('blockers', []):
            ensure_object(self.raw, item['blockerInstanceId'])
            for attacker in item.get('attackerInstanceIds', []):
                ensure_object(self.raw, attacker); pool.append((item['blockerInstanceId'], attacker))
        return pool

    def do_DeclareBlockersResp(self, response):
        pool = self.block_pool()
        selected = [(b['blockerInstanceId'], a) for b in response['declareBlockersResp'].get('selectedBlockers', [])
                    for a in b.get('selectedAttackerInstanceIds', [])]
        self.selection(pool, selected, lambda v:dict(kind='Block', blocker=v[0], attacker=v[1]),
                       decision='blockers', finish=dict(kind='FinishBlockers'))

    def do_SubmitBlockersReq(self, response):
        pool = self.block_pool()
        self.emit('blockers', [dict(kind='Block', blocker=b, attacker=a) for b,a in pool] + [dict(kind='FinishBlockers')], [len(pool)])

    def do_SelectTargetsResp(self, response):
        req = self.prompt.get('selectTargetsReq', {})
        body = response['selectTargetsResp'].get('target', {})
        groups = req.get('targets', [])
        group = next((g for g in groups if g.get('targetIdx',0) == body.get('targetIdx',0)), None)
        if group is None:
            raise SourceGap('target_group_missing')
        self.source(req.get('sourceId'))
        pool = [(o['targetInstanceId'], o.get('legalAction', 'SelectAction_Select')) for o in group.get('targets', [])]
        selected = [(o['targetInstanceId'], o.get('legalAction', 'SelectAction_Select')) for o in body.get('targets', [])]
        for i,_ in pool:ensure_object(self.raw, i)
        for chosen in selected:
            acts = [dict(kind='ChooseTarget', target=target(i)) for i,_ in pool]
            labels = [i for i,p in enumerate(pool) if p == chosen]
            self.emit('targets', acts, labels, context=dict(group_index=groups.index(group)),
                      extras=[dict(undo=mode.endswith('Unselect')) for _,mode in pool])

    def do_SubmitTargetsReq(self, response):
        req = self.prompt.get('selectTargetsReq')
        if req is None:raise SourceGap('target_request_missing')
        self.source(req.get('sourceId'))
        pool = [t['targetInstanceId'] for g in req.get('targets', []) for t in g.get('targets', [])
                if t.get('legalAction') == 'SelectAction_Select']
        for i in pool:ensure_object(self.raw,i)
        self.emit('targets', [dict(kind='ChooseTarget',target=target(i)) for i in pool] + [dict(kind='FinishTargets')], [len(pool)])

    def select_n(self, req, body, *, decision=None):
        if not req:raise SourceGap('selection_request_missing')
        pool = req.get('ids', [])
        if not pool and req.get('staticList') in ('StaticList_Colors','StaticList_BasicLandTypes'):
            pool = [1,2,3,4,5]
        elif not pool and req.get('listType')=='SelectionListType_Static':
            raise SourceGap('static_selection_domain_not_recorded:' + req.get('staticList','unknown'))
        context = req.get('context', '')
        identity = req.get('idType', '')
        self.source(req.get('sourceId'))
        if body.get('useArbitrary', '').startswith('OrderingType_OrderArbitrary'):
            # UI delegates the ordering. All offered permutations are acceptable;
            # this is a recorded component, not a preference for object ID zero.
            return
        selected = body.get('ids', [])
        if req.get('staticList')=='StaticList_BasicLandTypes':
            names=('Plains','Island','Swamp','Mountain','Forest')
            action=lambda i:dict(kind='ChooseEntryValue',value={'BasicLandType':names[i-1]})
            mode='entry_value';ordered=False
        elif req.get('staticList')=='StaticList_Colors':
            action=lambda i:dict(kind='ChooseMana',production=[int(j==i-1) for j in range(6)])
            mode='mana_choice';ordered=False
        elif context.endswith('TriggeredAbility'):
            action=lambda i:dict(kind='PutTrigger',id=i); mode='order_triggers'; ordered=True
            for i in pool:
                ensure_object(self.raw,i)
                if not any(s['id']==i for s in self.raw['waiting_triggers']):
                    obj=next(o for o in self.raw['objects'] if o['id']==i)
                    self.raw['waiting_triggers'].append(dict(id=i,card=i,source_card=obj.get('card'),targets=[]))
        elif identity == 'IdType_InstanceId':
            for i in pool:ensure_object(self.raw,i)
            kind = 'Discard' if context.endswith('Discard') else 'ChooseAdditionalCost' if context.endswith('NonMana_Payment') else 'ChooseHandCard'
            field = 'card' if kind == 'Discard' else 'object'
            action=lambda i:dict(kind=kind,**{field:i}); mode='discard' if kind=='Discard' else 'additional_cost' if kind=='ChooseAdditionalCost' else 'effect_choice'; ordered=False
        elif identity == 'IdType_ManaId':
            by_id = {m.get('manaId'):m for p in self.observation.get('players', []) for m in p.get('manaPool', [])}
            for solution in self.prompt.get('payCostsReq', {}).get('autoTapActionsReq', {}).get('autoTapSolutions', []):
                for a in solution.get('autoTapActions', []):
                    for unit in a.get('manaPaymentOption', {}).get('mana', []):by_id[unit.get('manaId')]=unit
            action=lambda i:dict(kind='PayCosts',payment=mana([by_id[i]]) if i in by_id else [None]*6);mode='pay_costs';ordered=False
        elif identity in ('IdType_AbilityGrpId', 5):
            # Only this IdType identifies ability text. Card IDs, prompt indexes,
            # and other generic selection domains must not acquire mode meaning.
            name = announcing_source_name(self.raw)
            action=lambda i:dict(kind='ChooseMode',mode=pool.index(i),
                                 _choice_semantics=arena_mode_semantics(i, name))
            mode='spell_mode';ordered=False
        else:
            action=lambda i:dict(kind='ChooseMode',mode=pool.index(i));mode='spell_mode';ordered=False
        self.selection(pool, selected, action, decision=decision or mode,
                       minimum=req.get('minSel',0), maximum=req.get('maxSel',len(pool)), ordered=ordered,
                       finish=dict(kind='FinishLibrarySelection') if req.get('minSel',0)<req.get('maxSel',len(pool)) else None,
                       repeats=req.get('validationType') in ('SelectionValidationType_Repeatable','SelectionValidationType_ArbitraryRepeats'),
                       selection_weights=req.get('weights') or None,
                       bounds_are_weighted=(context.endswith('NonMana_Payment') or decision=='additional_cost') and bool(req.get('weights')),
                       minimum_weight=req.get('minWeight',-2**31),maximum_weight=req.get('maxWeight',2**31-1),
                       context=dict(generic_selection=identity not in ('IdType_InstanceId','IdType_ManaId')),
                       extras=(lambda i:dict(ordinal=pool.index(i))) if identity not in ('IdType_InstanceId',) else None,
                       mark_selected=identity=='IdType_InstanceId')

    def do_SelectNResp(self,response):
        req = self.prompt.get('selectNReq') or self.prompt.get('payCostsReq',{}).get('paymentSelection')
        self.select_n(req, response['selectNResp'])

    def do_OptionalActionResp(self,response):
        value=response['optionalResp']['response']
        choices=['OptionResponse_Cancel_No','OptionResponse_Allow_Yes']
        if value not in choices:raise NotImplementedError(value)
        self.emit('optional_effect',[dict(kind='ChooseOptional',accept=False),dict(kind='ChooseOptional',accept=True)],[choices.index(value)])

    def do_NumericInputResp(self,response):
        req=self.prompt.get('numericInputReq',{})
        if 'maxValue' not in req:raise SourceGap('numeric_domain_missing')
        self.source(req.get('sourceId'))
        self.numeric(req.get('minValue',0),req['maxValue'],response['numericInputResp'].get('numericInputValue',0),step=req.get('stepSize',1))

    def do_CastingTimeOptionsResp(self,response):
        many=response['castingTimeOptionsResp'].get('castingTimeOptionResps')
        if many is not None:
            for body in many:
                self.do_CastingTimeOptionsResp({'castingTimeOptionsResp':{'castingTimeOptionResp':body}})
            return
        offers=self.prompt.get('castingTimeOptionsReq',{}).get('castingTimeOptionReq',[])
        body=response['castingTimeOptionsResp'].get('castingTimeOptionResp',{})
        kind=body.get('castingTimeOptionType')
        matches=[i for i,o in enumerate(offers) if o.get('castingTimeOptionType')==kind and o.get('ctoId')==body.get('ctoId')]
        if not matches:raise SourceGap('casting_options_missing')
        if len(matches)!=1:raise SourceGap('ambiguous_casting_option')
        offer=offers[matches[0]]
        self.source(offer.get('affectedId',offer.get('affectorId')))
        def action(o,i):
            typ=o['castingTimeOptionType'].removeprefix('CastingTimeOptionType_')
            if typ in ('Kicker','Done'):return dict(kind='ChooseKicker',pay=typ=='Kicker')
            if typ=='Bargain':return dict(kind='ChooseOptional',accept=True)
            return dict(kind='ChooseMode',mode=i)
        self.emit('spell_cost',[action(o,i) for i,o in enumerate(offers)],matches,context=dict(cost_choice=True),
                  extras=[dict(cost_choice=True,ordinal=i) for i in range(len(offers))])
        if 'numericInputReq' in offer:
            req=offer['numericInputReq'];val=body.get('numericInputResp',{}).get('numericInputValue',0)
            self.numeric(req.get('minValue',0),req['maxValue'],val,step=req.get('stepSize',1))
        if 'selectNReq' in offer:self.select_n(offer['selectNReq'],body.get('selectNResp',{}))
        if 'selectManaTypeReq' in offer:
            colors=offer['selectManaTypeReq'].get('manaColors',[])
            chosen=body.get('selectManaTypeResp',{}).get('manaColor')
            if chosen not in colors:raise SourceGap('mana_type_choice_missing')
            self.emit('mana_choice',[dict(kind='ChooseMana',production=mana([{'color':c,'count':1}])) for c in colors],
                      [colors.index(chosen)],extras=[dict(ordinal=i) for i in range(len(colors))])
        if 'modalReq' in offer:
            req=offer['modalReq'];pool=[v['grpId'] for v in req.get('modalOptions',[])]
            selected=body.get('chooseModalResp',{}).get('grpIds',[])
            name=announcing_source_name(self.raw)
            def modal_action(identifier):
                options=[v for v in req.get('modalOptions',[]) if v['grpId']==identifier]
                semantics=arena_mode_semantics(identifier, name,
                                               mode_costs=options[0].get('modeCost'))
                if any(v.get('modeCost')!=options[0].get('modeCost') for v in options[1:]):
                    # Duplicate group IDs with conflicting costs are not enough
                    # evidence to select one of the costs by list position.
                    semantics.update(additional_mana=None, additional_mana_known=False)
                return dict(kind='ChooseMode',mode=pool.index(identifier),_choice_semantics=semantics)
            self.selection(pool,selected,modal_action,decision='spell_mode',
                           minimum=req.get('minSel',0),maximum=req.get('maxSel',len(pool)),
                           repeats=req.get('repeatedSelectAllowed',False),
                           selection_weights=[v.get('weight',1) for v in req.get('modalOptions',[])] if req.get('isWeighted') else None,
                           bounds_are_weighted=req.get('isWeighted',False),
                           finish=dict(kind='FinishLibrarySelection') if req.get('minSel',0)<req.get('maxSel',0) else None)

    def do_EffectCostResp(self,response):
        req=self.prompt.get('payCostsReq',{}).get('effectCostReq',{})
        body=response['effectCostResp']
        if body.get('effectCostType')=='EffectCostType_Select':
            self.select_n(req.get('costSelection'),body.get('costSelection',{}),decision='additional_cost')
        elif body.get('effectCostType')=='EffectCostType_SelectCounter':
            self.counters(req.get('costSelectCounter',req.get('selectCountersReq',{})),body.get('costSelectCounter',body.get('selectCountersResp',{})))
        else:raise NotImplementedError(body.get('effectCostType'))

    def do_PerformAutoTapActionsResp(self,response):
        req=self.prompt.get('payCostsReq',{})
        offers=req.get('autoTapActionsReq',{}).get('autoTapSolutions',[])
        if not offers:raise SourceGap('autotap_solutions_missing')
        body=response.get('performAutoTapActionsResp',{})
        selected=body.get('autoTapSolutionIndex',body.get('solutionIndex',0))
        actions=[]
        for offer in offers:
            units=[unit for a in offer.get('autoTapActions',[]) for unit in a.get('manaPaymentOption',{}).get('mana',[])]
            actions.append(dict(kind='PayCosts',payment=mana(units)))
        self.emit('pay_costs',actions,[selected],extras=[dict(ordinal=i) for i in range(len(actions))])

    def do_GroupResp(self,response):
        req=self.prompt.get('groupReq',{})
        pool=req.get('instanceIds',[]);specs=req.get('groupSpecs',[])
        groups=response['groupResp'].get('groups',[])
        if not specs or not pool:raise SourceGap('group_request_missing')
        for i in pool:ensure_object(self.raw,i)
        context=req.get('context')
        # Select the distinguished subset, then order it if ordering matters.
        # London bottom, scry/surveil graveyard/bottom use existing engine roles.
        for index,spec in enumerate(specs):
            group=next((g for g in groups if g.get('zoneType')==spec.get('zoneType') and g.get('subZoneType')==spec.get('subZoneType')),None)
            if group is None:raise SourceGap('group_response_missing')
            if index==0 and len(specs)>1:continue  # Complement is determined by later groups.
            selected=group.get('ids',[])
            if context=='GroupingContext_LondonMulligan':
                action=lambda i:dict(kind='Bottom',card=i);decision='bottom'
            else:
                destination='Graveyard' if spec.get('zoneType')=='ZoneType_Graveyard' else 'Bottom' if spec.get('subZoneType')=='SubZoneType_Bottom' else 'Top'
                action=lambda i:dict(kind='ArrangeLibrary',card=i,destination=destination);decision='library_choice'
            self.selection(pool,selected,action,decision=decision,minimum=max(0,spec.get('lowerBound',0)),
                           maximum=min(len(pool),spec.get('upperBound',len(pool))),
                           finish=dict(kind='FinishLibrarySelection'),
                           context=dict(grouping=True,group_index=index),mark_selected=True)
            pool=[i for i in pool if i not in selected]

    def do_OrderResp(self,response):
        req=self.prompt.get('orderReq',{})
        pool=req.get('ids',[]);body=response['orderResp']
        if body.get('ordering','').startswith('OrderingType_OrderArbitrary'):return
        for i in pool:ensure_object(self.raw,i)
        self.selection(pool,body.get('ids',[]),lambda i:dict(kind='OrderLibraryBottom',card=i),
                       decision='library_choice',minimum=len(pool),maximum=len(pool),ordered=True,mark_selected=True)

    def do_SearchResp(self,response):
        req=self.prompt.get('searchReq')
        if req is None:raise SourceGap('search_request_missing')
        pool=req.get('itemsToSearch',req.get('ids',[]))
        if pool and isinstance(pool[0],dict):pool=[v['instanceId'] for v in pool]
        for i in pool:ensure_object(self.raw,i,zone='Library')
        self.selection(pool,response['searchResp'].get('itemsFound',[]),lambda i:dict(kind='ChooseSearch',card=i),
                       decision='library_search',minimum=0 if req.get('allowFailToFind') else req.get('minFind',0),
                       maximum=req.get('maxFind',len(pool)),finish=dict(kind='FinishSearch'),mark_selected=True)

    def grouped(self,req,body,*,search=False):
        groups=req.get('groups',[])
        pool=[(g.get('groupId',n),i) for n,g in enumerate(groups) for i in g.get('ids',[])]
        selected=[(g.get('groupId',n),i) for n,g in enumerate(body.get('groups',[])) for i in g.get('ids',[])]
        for _,i in pool:ensure_object(self.raw,i,zone='Library' if search else '')
        action=(lambda v:dict(kind='ChooseSearch',card=v[1])) if search else (lambda v:dict(kind='ChooseHandCard',object=v[1]))
        self.selection(pool,selected,action,decision='library_search' if search else 'effect_choice',
                       minimum=req.get('minTotalSel',0),maximum=req.get('maxFind',req.get('maxTotalSel',len(pool))),
                       finish=dict(kind='FinishSearch' if search else 'FinishLibrarySelection'),
                       extras=lambda v:dict(ordinal=[g.get('groupId',n) for n,g in enumerate(groups)].index(v[0])))

    def do_SearchFromGroupsResp(self,response):
        self.grouped(self.prompt.get('searchFromGroupsReq',{}),response['searchFromGroupsResp'],search=True)

    def do_SelectFromGroupsResp(self,response):
        self.grouped(self.prompt.get('selectFromGroupsReq',{}),response['selectFromGroupsResp'])

    def do_SelectNGroupResp(self,response):
        req=self.prompt.get('selectNGroupReq',{});groups=req.get('groups',[])
        pool=[g.get('groupId',i) for i,g in enumerate(groups)]
        body=response['selectNGroupResp'];selected=body.get('selectedgroupids',body.get('groupIds',body.get('ids',[])))
        self.selection(pool,selected,lambda i:dict(kind='ChooseMode',mode=pool.index(i)),decision='effect_choice',
                       minimum=req.get('minSel',0),maximum=req.get('maxSel',len(pool)),
                       finish=dict(kind='FinishLibrarySelection'),context=dict(grouping=True),
                       extras=lambda i:dict(select_group=True,group_size=len(groups[pool.index(i)].get('ids',[]))))

    def do_SelectReplacementResp(self,response):
        offers=self.prompt.get('selectReplacementReq',{}).get('replacements',[])
        chosen=response['selectReplacementResp']['replacement']
        matches=[i for i,o in enumerate(offers) if all(o.get(k)==chosen.get(k) for k in ('replacementEffectId','objectInstance','abilityGrpId'))]
        for o in offers:ensure_object(self.raw,o.get('objectInstance'))
        self.emit('replacement',[dict(kind='ChooseReplacement',source=o.get('objectInstance'),
                                      ability=ability_identity(o, self.by_native.get(o.get('objectInstance')))) for o in offers],matches,
                  context=dict(replacement_choice=True),extras=[dict(replacement_choice=True,ordinal=i) for i in range(len(offers))])

    def counters(self,req,body):
        pool=[(p.get('instanceId'),p.get('counterType')) for p in req.get('counterPairs',[])]
        selected=[(p.get('instanceId'),p.get('counterType')) for p in body.get('selections',[])]
        for i,_ in pool:ensure_object(self.raw,i)
        self.source(req.get('sourceId'))
        def counter_action(value):
            pairs=[p for p in req.get('counterPairs',[])
                   if (p.get('instanceId'),p.get('counterType'))==value]
            count=pairs[0].get('count',0)
            known=(type(count) is int and count>=0
                   and all(p.get('count',0)==count for p in pairs[1:]))
            semantics=arena_counter_semantics(value[1])
            # CounterPair.count is inventory in the request, not the quantity
            # selected in the reply. Keep the affected-object role separately.
            semantics.update(available_count=count if known else None,
                             available_count_known=known)
            semantics['provenance'].update(instance_id=value[0],
                                           request_minimum=req.get('minSel',0),
                                           request_maximum=req.get('maxSel',len(pool)))
            return dict(kind='ChooseHandCard',object=value[0],_choice_semantics=semantics)
        self.selection(pool,selected,counter_action,decision='target_counter_removal',
                       minimum=req.get('minSel',0),maximum=req.get('maxSel',len(pool)),
                       finish=dict(kind='FinishTargetCounterRemoval'),extras=lambda v:dict(ordinal=pool.index(v)))

    def do_SelectCountersResp(self,response):
        self.counters(self.prompt.get('selectCountersReq',{}),response['selectCountersResp'])

    def do_DistributionResp(self,response):
        req=self.prompt.get('distributionReq',{})
        pool=req.get('targetIds',[]);amounts={a['instanceId']:a.get('amount',0) for a in response['distributionResp'].get('distributions',[])}
        if any(i not in pool for i in amounts):raise SourceGap('distribution_target_missing')
        remaining=req.get('maxAmount')
        if remaining is None:raise SourceGap('distribution_domain_missing')
        for i in pool:
            ensure_object(self.raw,i)
            self.raw['targeting_group']=pool.index(i)
            chosen=amounts.get(i,0)
            self.numeric(0,remaining,chosen,action='AllocateTargetAmount',field='amount',decision='target_amount')
            remaining-=chosen

    def do_AssignDamageResp(self,response):
        req=self.prompt.get('assignDamageReq',{})
        offers=req.get('damageAssigners',[])
        for body in response['assignDamageResp'].get('assigners',[]):
            offer=next((a for a in offers if a['instanceId']==body['instanceId']),None)
            if offer is None:raise SourceGap('damage_assigner_missing')
            self.source(offer['instanceId']);remaining=offer.get('totalDamage',0)
            chosen={a['instanceId']:a.get('assignedDamage',0) for a in body.get('assignments',[])}
            for index,item in enumerate(offer.get('assignments',[])):
                i=item['instanceId'];ensure_object(self.raw,i)
                # minDamage is the displayed lethal threshold (it can exceed
                # totalDamage), not a lower bound on the user's allocation.
                hi=min(remaining,item.get('maxDamage',remaining));lo=0
                if index==len(offer.get('assignments',[]))-1:lo=remaining
                values=list(range(lo,hi+1))
                self.emit('damage',[dict(kind='AssignDamage',target=target(i),amount=n) for n in values],
                          [values.index(chosen.get(i,0))] if chosen.get(i,0) in values else [],
                          context=dict(position=index,required_count=item.get('minDamage')))
                remaining-=chosen.get(i,0)

    def do_SubmitDeckResp(self,response):
        req=self.prompt.get('submitDeckReq',{}).get('deck');body=response['submitDeckResp'].get('deck')
        if req is None or body is None:raise SourceGap('sideboard_starting_deck_missing')
        before=Counter(req.get('deckCards',[]));after=Counter(body.get('deckCards',[]))
        side=Counter(req.get('sideboardCards',[]));newside=Counter(body.get('sideboardCards',[]))
        if before+side != after+newside:raise SourceGap('sideboard_pool_changed')
        for gid in before+side:
            ensure_object(self.raw,-gid,name=self.mapping.get(gid),zone='Deck' if before[gid] else 'Sideboard')
        for removal,counts,selected in ((True,before,list((before-after).elements())),(False,side,list((after-before).elements()))):
            pool=list(counts)
            self.selection(pool,selected,lambda gid:dict(kind='ChooseHandCard',object=-gid),decision='effect_choice',
                           minimum=0,maximum=sum(counts.values()),finish=dict(kind='FinishLibrarySelection'),repeats=True,
                           context={'sideboard_remove' if removal else 'sideboard_add':True},
                           extras=lambda gid:dict(sideboard_out=removal,sideboard_in=not removal))
