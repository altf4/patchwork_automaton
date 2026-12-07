"""Detect sacrifices and recipient choices with a strictly better legal option."""
from .blunder_catalogue import object_definition, token_identity
from .blunder_rules import _field_payoff, item_program


_TOKEN_STATE = ('name', 'card', 'owner', 'controller', 'kinds', 'colors', 'keywords',
                'abilities', 'token', 'tapped', 'summoning_sick', 'entered_this_turn',
                'granted_subtypes', 'used_abilities', 'exhausted_abilities')
_CHOICE_HAZARDS = ('temporary_controls', 'retarget', 'replacement_choice', 'delayed_sacrifices',
                   'delayed_returns', 'death_exile_replacements')


def _plain_token(obj):
    if not token_identity(obj) or (obj.get('abilities') or {}).get('grants'):
        return False
    native = object_definition(obj)
    return bool(native and native.get('is_simple_creature'))


def _ref(ref):
    if isinstance(ref, dict) and 'card' in ref and 'generation' in ref:
        return ref['card'], ref['generation']
    return None


def _source(item):
    return (item.get('source') or {}).get('card')


def _field(raw):
    return [obj for obj in raw['objects'] if obj['zone'] == 'Battlefield']


def _safe_board(raw, field, seat, benefit=False):
    if any(raw.get(key) for key in _CHOICE_HAZARDS):
        return False
    events = {'library', 'target'} if benefit else {'death'}
    for obj in field:
        if not _plain_token(obj) and _field_payoff(obj, events, seat):
            return False
    return True


def _equipment(field, obj):
    result = []
    for gear in field:
        anchor = gear.get('attached_to')
        if anchor is None or anchor not in (obj['id'], obj['reference']):
            continue
        if gear['controller'] != obj['controller']:
            return None
        native = object_definition(gear) or {}
        equipment = native.get('equipment')
        if (not equipment or equipment.get('keywords') or native.get('triggered')
                or native.get('has_static_modifiers') or native.get('replacements')):
            return None
        power, toughness = equipment.get('power'), equipment.get('toughness')
        if type(power) is not int or type(toughness) is not int or min(power, toughness) < 0:
            return None
        result.append((power, toughness))
    return result


def _better_to_keep(field, chosen, alternate):
    if (any(chosen.get(key) != alternate.get(key) for key in _TOKEN_STATE)
            or any(obj.get('damage') or obj.get('attacking') or obj.get('phased_out')
                   or obj.get('cast_for_warp') or obj.get('temporary_copy') for obj in (chosen, alternate))):
        return False
    gear, other_gear = _equipment(field, chosen), _equipment(field, alternate)
    if gear is None or other_gear != []:
        return False
    counters, other_counters = chosen['counters'], alternate['counters']
    if any(counters.get(key, 0) != other_counters.get(key, 0) for key in
           counters.keys() | other_counters.keys() if key != 'plus_one'):
        return False
    plus = counters.get('plus_one', 0) - other_counters.get('plus_one', 0)
    if plus < 0:
        return False
    power = plus + sum(amount[0] for amount in gear)
    toughness = plus + sum(amount[1] for amount in gear)
    return ((power > 0 or toughness > 0) and chosen['power'] - alternate['power'] == power
            and chosen['toughness'] - alternate['toughness'] == toughness)


def _edict(item):
    program = item_program(item) or ()
    prompts = [step for step in program if step['op'] == 'ChooseObjects']
    return (len(prompts) == 1 and prompts[0].get('kind') == 'Sacrifice'
            and prompts[0].get('players') in ('Each', 'Targeted', 'Opponent')
            and prompts[0].get('amount') == 1 and prompts[0].get('optional_skip') is None)


def _sacrifice(raw, action, seat):
    choice = raw.get('effect_choice') or {}
    item = raw.get('resolving') or {}
    source = _source(item)
    if (raw.get('decision') != 'effect_choice' or choice.get('kind') != 'Sacrifice'
            or choice.get('optional') is not False or choice.get('amount') != 1
            or raw.get('stack') or raw.get('blocks') or raw.get('attack_declarations')
            or not _edict(item)):
        return None
    chosen_ref = _ref(action.get('object'))
    if chosen_ref is None:
        return None
    field = _field(raw)
    tokens = {_ref(obj['reference']): obj for obj in field if obj.get('controller') == seat
              and obj.get('owner') == seat and obj['kinds'] & 1
              and _plain_token(obj)}
    chosen = tokens.get(chosen_ref)
    if (chosen is None or (chosen.get('abilities') or {}).get('grants')
            or not _safe_board(raw, field, seat)):
        return None
    for alternate in raw['actions']:
        ref = _ref(alternate.get('object'))
        if ref != chosen_ref and alternate.get('kind') == 'Sacrifice' and ref in tokens:
            if _better_to_keep(field, chosen, tokens[ref]):
                return dict(kind='sacrifice_stronger_token', card=chosen['name'], effect=source,
                            target=action['object'], alternative=alternate,
                            sacrifice_count=raw['players'][int(seat[1])].get('permanents_sacrificed_this_turn', 0),
                            reason='Sacrificed a stronger token while an otherwise equivalent, weaker token was legal.')
    return None


def _benefit(item):
    if item.get('is_copy') or item.get('borrowed_slot') is not None:
        return None
    program = item_program(item) or ()
    recipient_ops = []
    for step in program:
        if step['op'] == 'SelectGroup':
            if step['group'] != 0:
                break
            continue
        recipient_ops.append(step)
    results = []
    for step in recipient_ops:
        op = step['op']
        if op in ('IfGift', 'GiveGift', 'SearchTargetPlayer'):
            continue
        if step.get('players') != 'Targeted':
            return None
        amount = step.get('amount')
        if op == 'DrawPowerOfTwoChosenX' and type(item.get('x')) is int and 0 <= item['x'] <= 8:
            results.append(('draw', 2 ** item['x']))
        elif op in ('Draw', 'GainLife') and type(amount) is int and amount > 0:
            results.append(('draw' if op == 'Draw' else 'life', amount))
        else:
            return None
    return results[0] if len(results) == 1 else None


def _target(seat):
    return dict(kind='ChooseTarget', target={'Player': seat})


def _can_take(raw, seat, enemy, benefit):
    first, second = (raw['players'][int(player[1])] for player in (seat, enemy))
    if benefit[0] == 'draw':
        n = benefit[1]
        # Allow room for the next draw and do not count giving cards that
        # would force a cleanup discard or put the opponent near decking.
        return (first['library_count'] >= n + 2 and second['library_count'] >= n + 3
                and (second.get('hand_count', 0) + n <= 7 or second.get('no_maximum_hand_size')))
    return first['life'] > 0 and second['life'] > 0


class ChoiceBlunders:
    def __init__(self):
        self._sacrifice = None
        self._target = None
        self._passed = False

    def _sacrifice_result(self, raw, seq):
        event, self._sacrifice = self._sacrifice, None
        if event is None or raw['turn'] != event['turn'] or raw.get('outcome'):
            return None
        seat = int(event['seat'][1])
        if raw['players'][seat].get('permanents_sacrificed_this_turn', 0) != event['sacrifice_count'] + 1:
            return None
        retained = {_ref(obj['reference']) for obj in _field(raw)}
        if _ref(event['target']) not in retained and _ref(event['alternative']['object']) in retained:
            return dict(event, commit_seq=seq)
        return None

    def _benefit_result(self, raw, seq):
        watch = self._target
        if watch is None:
            return None
        if raw['turn'] != watch['event']['turn'] or raw.get('retarget'):
            self._target = None
            return None
        item = next((s for s in raw['stack'] if _ref((s.get('source') or {}).get('object')) == watch['source']
                     and s['kind'] == watch['item_kind'] and not s.get('is_copy')), None)
        if item is not None:
            targets = [t['target']['Player'] for t in item['targets'] if 'Player' in t['target']]
            if raw['stack'][-1]['id'] != item['id'] or targets != [watch['enemy']]:
                self._target = None
            else:
                watch['stack_id'] = item['id']
                watch['before'] = raw['players'][int(watch['enemy'][1])]
        elif 'stack_id' in watch:
            self._target = None
            if not self._passed or raw.get('outcome'):
                return None
            beneficiary = raw['players'][int(watch['enemy'][1])]
            before = watch['before']
            kind, amount = watch['benefit']
            if kind == 'draw':
                actual = beneficiary['cards_drawn_this_turn'] - before['cards_drawn_this_turn']
                if before['library_count'] - beneficiary['library_count'] != amount:
                    return None
            else:
                actual = beneficiary['life'] - before['life']
            if actual == amount:
                return dict(watch['event'], stack_id=watch['stack_id'], commit_seq=seq)
        elif _ref(((raw.get('announcing') or {}).get('source') or {}).get('object')) != watch['source']:
            self._target = None
        return None

    def observe(self, raw, *, source, actions, seq):
        event = self._sacrifice_result(raw, seq) if self._sacrifice else None
        benefit_event = self._benefit_result(raw, seq) if self._target else None
        self._passed = bool(actions) and all(a.get('kind') == 'Pass' for a in actions)
        if source != 'policy' or len(actions) != 1:
            return event or benefit_event
        action = actions[0]
        kind = action.get('kind')
        if kind not in ('Sacrifice', 'ChooseTarget'):
            return event or benefit_event
        seat = raw.get('actor')
        if seat not in ('P0', 'P1') or action not in raw['actions']:
            return event or benefit_event
        origin = dict(seat=seat, turn=raw['turn'], step=raw['step'], seq=seq)
        if kind == 'Sacrifice':
            candidate = _sacrifice(raw, action, seat)
            if candidate:
                self._sacrifice = dict(candidate, **origin)
        elif raw.get('decision') == 'targets':
            enemy = 'P1' if seat == 'P0' else 'P0'
            item = raw.get('announcing') or {}
            benefit = _benefit(item)
            ref = _ref((item.get('source') or {}).get('object'))
            if (benefit and ref and item.get('controller') == seat and action == _target(enemy)
                    and _target(seat) in raw['actions'] and _can_take(raw, seat, enemy, benefit)
                    and _safe_board(raw, _field(raw), seat, benefit=True)):
                details = dict(origin, kind='benefit_opponent', card=_source(item), target=action['target'],
                               alternative=_target(seat), benefit=dict(kind=benefit[0], amount=benefit[1]),
                               reason='Gave the opponent a positive effect that could have targeted its own controller.')
                self._target = dict(event=details, source=ref, enemy=enemy, benefit=benefit, item_kind=item['kind'])
        return event or benefit_event
