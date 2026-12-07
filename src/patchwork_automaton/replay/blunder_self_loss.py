"""Witness an immediate native loss from a voluntary draw or life payment."""
import re

from .blunder_rules import _text


# Schema 227 trigger slots distinguish, for example, Solemn's optional search
# on entry from its optional draw on death. Armor Wars counts controlled artifacts.
_MAY_DRAW = {
    ('Armor Wars', 0): 'artifacts',
    ('Byway Barterer', 0): 2,
    ('Cactarantula', 0): 1,
    ('Duelist of the Mind', 0): 1,
    ('Mister Fantastic, Reed Richards', 0): 1,
    ('Oblivious Bookworm', 0): 1,
    ('Projektor Inspector', 0): 1,
    ('Rook Turret', 0): 1,
    ('Solemn Simulacrum', 1): 1,
    ('Stadium Tidalmage', 0): 1,
    ('Tenured Concocter', 0): 1,
    ('Vaultguard Trooper', 0): 2,
}
_PAID_DRAW = re.compile(r'\byou may (discard a card|sacrifice (?:another |an? )?[^.\n]+)\. '
                        r'if you do, draw (a card|two cards|three cards)\.(?:\n|$)')
_DRAWS = {'a card': 1, 'two cards': 2, 'three cards': 3}


def _optional_draw(raw, action, seat):
    item = raw.get('resolving') or {}
    if item.get('controller') != seat or item.get('is_copy') or item.get('borrowed_slot') is not None:
        return None
    name = (item.get('source') or {}).get('card')
    if not name:
        return None
    if raw['decision'] == 'optional_effect' and action == {'kind': 'ChooseOptional', 'accept': True}:
        kind = item.get('kind')
        if not isinstance(kind, dict):
            return None
        slot = kind.get('TriggeredAbility', {}).get('ability')
        draws = _MAY_DRAW.get((name, slot))
        if draws == 'artifacts':
            draws = sum(1 for obj in raw['objects'] if obj['zone'] == 'Battlefield'
                        and obj['controller'] == seat and obj['kinds'] & 16)
        alternative = dict(kind='ChooseOptional', accept=False)
    else:
        choice = raw.get('effect_choice') or {}
        if (raw['decision'] != 'effect_choice' or not choice.get('optional')
                or choice.get('amount') != 1 or action['kind'] not in ('Discard', 'Sacrifice')
                or choice.get('kind') != action['kind']):
            return None
        # At this native payment prompt declining skips the draw. Admit only
        # an unambiguous printed payment clause that ends with drawing cards.
        text = _text(name) or ''
        match = _PAID_DRAW.search(text)
        if not match or text.count('you may') != 1 or not match[1].startswith(action['kind'].lower()):
            return None
        draws = _DRAWS[match[2]]
        alternative = dict(kind='DeclineEffectPayment')
    if draws and alternative in raw['actions']:
        return name, draws, alternative, item.get('id')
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
