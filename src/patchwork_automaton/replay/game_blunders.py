"""Observe committed, policy-initiated plays in a RustMage Direct game."""

from collections.abc import Mapping

from .blunder_answers import answer_context, classify_answer
from .blunder_rules import classify_commit, supported_cast
from .blunder_self_loss import OptionalSelfLoss
from .blunder_windows import WindowBlunders, supported_window_cast


def _cast_context(raw, card_id, seat, seq):
    objects = raw['objects']
    card = next((obj for obj in objects if obj['id'] == card_id), None)
    if card is None:
        return None
    field = [obj for obj in objects if obj['zone'] == 'Battlefield']
    return dict(card_id=card_id, card=card['name'], seat=seat, seq=seq, turn=raw['turn'],
                step=raw['step'], field=field, clear_stack=not raw['stack'],
                answer_context=answer_context(raw, card['name']),
                opponent_creatures=sum(1 for obj in field if obj['controller'] != seat and obj['kinds'] & 1),
                only_lands=all(obj['kinds'] == 2 for obj in field))


class GameBlunders:
    """One observer per game. Each frame precedes its successfully applied actions."""

    def __init__(self):
        self.events = []
        self._pending = {}
        self._entries = {}
        self._previous_stack = set()
        self._last_seq = -1
        self._windows = WindowBlunders()
        self._self_loss = OptionalSelfLoss()
        self._casts = {seat: dict(policy_casts=0, supported_casts=0) for seat in ('P0', 'P1')}

    def observe(self, raw, *, source, actions, seq):
        if seq != self._last_seq + 1:
            raise ValueError('Nonconsecutive blunder observation frames')
        self._last_seq = seq
        self.events.extend(self._windows.advance(raw, seq, source, actions))
        loss = self._self_loss.observe(raw, source=source, actions=actions, seq=seq)
        if loss is not None:
            self.events.append(loss)
        stack = raw['stack']
        current_stack = {item['id'] for item in stack}
        for item in stack:
            if item['id'] in self._previous_stack or item.get('is_copy'):
                continue
            origin = item.get('source') or {}
            key = (item['controller'], origin.get('id'))
            ref = origin.get('object') or {}
            if item['kind'] == 'Spell':
                cast = self._pending.pop(key, None)
                if cast is None or origin.get('card') != cast['card']:
                    continue
                counts = self._casts[key[0]]
                counts['policy_casts'] += 1
                counts['supported_casts'] += int(supported_cast(item) or supported_window_cast(item))
                self._windows.commit(raw, item, cast, seq)
                # The entry trigger belongs to the new battlefield incarnation.
                if cast['card'] == 'Awaken the Honored Dead' and ref.get('generation') is not None:
                    self._entries[key] = (ref['generation'] + 1, cast)
            elif isinstance(item['kind'], Mapping) and 'TriggeredAbility' in item['kind']:
                entry = self._entries.get(key)
                if entry is None or entry[0] != ref.get('generation') or entry[1]['turn'] != raw['turn']:
                    continue
                cast = entry[1]
            else:
                continue
            match = classify_answer(raw, item, cast) or classify_commit(raw, item, cast)
            if match:
                self.events.append(dict(seat=key[0], card=cast['card'], turn=cast['turn'],
                                        step=cast['step'], seq=cast['seq'], commit_seq=seq,
                                        stack_id=item['id'], **match))
                self._entries.pop(key, None)
        self._previous_stack = current_stack
        # A cancelled announcement must never be attributed to a later free cast
        # of the same physical card. Complex, suspended announcements abstain.
        announcing = raw.get('announcing') or {}
        announcing_card = (announcing.get('source') or {}).get('id')
        self._pending = {key: cast for key, cast in self._pending.items()
                         if key[1] == announcing_card and cast['turn'] == raw['turn']}
        self._entries = {key: entry for key, entry in self._entries.items() if entry[1]['turn'] == raw['turn']}
        if source == 'policy':
            for action in actions:
                if action.get('kind') in ('AnnounceCast', 'Cast'):
                    seat, card_id = raw['actor'], action['card']
                    cast = _cast_context(raw, card_id, seat, seq)
                    if cast is not None:
                        self._pending[seat, card_id] = cast

    def result(self):
        # A single voluntary decision can satisfy more than one detector.
        decisions = {}
        for event in self.events:
            decisions.setdefault((event['seq'], event['seat']), event)
        return dict(version=2, events=[decisions[key] for key in sorted(decisions)],
                    cast_coverage={seat: counts.copy() for seat, counts in self._casts.items()})
