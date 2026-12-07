"""Witness an immediate native loss from a voluntary draw or life payment."""
from .blunder_rules import item_program


def _draw_amount(raw, instruction, seat):
    if instruction['op'] not in ('Draw', 'DrawScaled') or instruction.get('players') != 'Controller':
        return None
    amount = instruction.get('amount')
    if type(amount) is int:
        return amount
    if (not isinstance(amount, dict) or amount.get('kind') != 'Count' or amount.get('zone') != 'Battlefield'
            or amount.get('relation') != 0 or amount.get('exclude') or amount.get('subtype')
            or amount.get('other') or amount.get('basic') or amount.get('cards_only')):
        return None
    kinds = amount.get('kinds')
    if type(kinds) is not int or not kinds:
        return None
    return sum(obj['zone'] == 'Battlefield' and obj['controller'] == seat and obj['kinds'] & kinds != 0
               for obj in raw['objects'])


def _optional_draw(raw, action, seat):
    item = raw.get('resolving') or {}
    if item.get('controller') != seat or item.get('is_copy') or item.get('borrowed_slot') is not None:
        return None
    name = (item.get('source') or {}).get('card')
    program = item_program(item)
    if not name or not program:
        return None
    if raw['decision'] == 'optional_effect' and action == {'kind': 'ChooseOptional', 'accept': True}:
        offers = [(index, step['skip']) for index, step in enumerate(program)
                  if step['op'] in ('May', 'MayDraw') and type(step.get('skip')) is int]
        alternative = dict(kind='ChooseOptional', accept=False)
    else:
        choice = raw.get('effect_choice') or {}
        if (raw['decision'] != 'effect_choice' or not choice.get('optional')
                or choice.get('amount') != 1 or action['kind'] not in ('Discard', 'Sacrifice')
                or choice.get('kind') != action['kind']):
            return None
        offers = [(index, step['optional_skip']) for index, step in enumerate(program)
                  if step['op'] == 'ChooseObjects' and step.get('kind') == action['kind']
                  and step.get('players') == 'Controller' and step.get('amount') == 1
                  and type(step.get('optional_skip')) is int]
        alternative = dict(kind='DeclineEffectPayment')
    if len(offers) != 1 or alternative not in raw['actions']:
        return None
    index, length = offers[0]
    accepted = program[index + 1:index + 1 + length]
    declined = program[index + 1 + length:]
    if any(step['op'] != 'Draw' or step.get('players') != 'Opponent' for step in declined):
        return None
    draws = [_draw_amount(raw, step, seat) for step in accepted
             if not (step['op'] == 'DiscardHand' or
                     (step['op'] == 'Draw' and step.get('players') == 'Opponent'))]
    if len(draws) == 1 and draws[0]:
        return name, draws[0], alternative, item.get('id')
    return None


class OptionalSelfLoss:
    def __init__(self):
        self._pending = None

    def observe(self, raw, *, source, actions, seq):
        """Return an event only if the next observed position confirms the actual loss."""
        pending = self._pending
        self._pending = None
        if pending is not None and raw.get('outcome') is not None:
            return self._finish(raw, pending, seq)
        if source != 'policy' or len(actions) != 1:
            return None
        action = actions[0]
        kind = action.get('kind')
        if (kind not in ('ChooseOptional', 'Discard', 'Sacrifice', 'ChooseEntryLife')
                or raw.get('decision') not in ('optional_effect', 'effect_choice', 'entry_life')):
            return None
        seat = raw['actor']
        players = raw['players']
        if (seat not in ('P0', 'P1') or action not in raw['actions'] or
                any(player['life'] <= 0 or player.get('poison_counters', 0) >= 10 for player in players)):
            return None
        player = players[int(seat[1])]
        if kind == 'ChooseEntryLife':
            choice = raw.get('entry_life') or {}
            decline = dict(kind='ChooseEntryLife', pay=False)
            if (raw['decision'] != 'entry_life' or action.get('pay') is not True or decline not in raw['actions']
                    or not choice.get('card') or choice.get('cost') != player['life']):
                return None
            details = dict(card=choice['card'], cause='life_payment', alternative=decline,
                           life_before=player['life'], life_paid=choice['cost'])
        else:
            draw = _optional_draw(raw, action, seat)
            if not draw or player['library_count'] >= draw[1]:
                return None
            name, draws, decline, stack_id = draw
            details = dict(card=name, cause='overdraw', alternative=decline, stack_id=stack_id,
                           library_before=player['library_count'], draws_required=draws,
                           drawn_before=player['cards_drawn_this_turn'])
        self._pending = dict(kind='optional_self_loss', seq=seq, turn=raw['turn'], step=raw['step'],
                             seat=seat, **details)
        return None

    @staticmethod
    def _finish(raw, event, seq):
        seat = event['seat']
        enemy = 'P1' if seat == 'P0' else 'P0'
        if (raw['outcome'] != {'Winner': enemy} or seq != event['seq'] + 1 or raw['turn'] != event['turn']
                or raw['step'] != event['step']):
            return None
        player = raw['players'][int(seat[1])]
        if player.get('poison_counters', 0) >= 10:
            return None
        if event['cause'] == 'life_payment':
            if player['life'] != 0:
                return None
            reason = 'Paying the optional entry cost reduced life to zero. The land could enter tapped.'
        else:
            if (player['library_count'] != 0 or player['life'] <= 0
                    or player['cards_drawn_this_turn'] - event['drawn_before'] != event['library_before']):
                return None
            reason = 'The optional draw exceeded the remaining library and immediately lost the game.'
        return dict(event, commit_seq=seq, reason=reason)
