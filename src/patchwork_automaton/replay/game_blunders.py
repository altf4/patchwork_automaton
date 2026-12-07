"""Observe committed, policy-initiated plays in a RustMage Direct game."""

from collections.abc import Mapping

from .blunder_answers import answer_context, classify_answer
from .blunder_choices import ChoiceBlunders
from .blunder_combat import CombatBlunders
from .blunder_damage import WastedDamage, supported_damage_cast
from .blunder_effects import classify_spell_blunder, supported_effect_cast
from .blunder_rules import classify_commit, supported_cast
from .blunder_self_loss import OptionalSelfLoss
from .blunder_stack import StackBlunders, supported_stack_cast
from .blunder_windows import WindowBlunders, supported_window_cast


_TYPED_FLAGS = {'remove_own_creature', 'pump_opposing_creature', 'empty_creature_sweeper'}
_ORDINARY_CAST_ACTIONS = {'AnnounceCast', 'Cast'}
_FACE_CAST_ACTIONS = {'AnnounceAdventure', 'AnnounceOmen', 'AnnounceBack'}
_CAST_FACES = {'Adventure', 'Omen', 'Back'}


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


def _unique(events):
    decisions = {}
    for event in events:
        decisions.setdefault((event['seq'], event['seat']), event)
    return [decisions[key] for key in sorted(decisions)]


class GameBlunders:
    """One observer per game. Each frame precedes its successfully applied actions."""

    def __init__(self, *, native_combat=False):
        self.events = []
        self._added = []
        self._typed = []
        self._pending = {}
        self._entries = {}
        self._previous_stack = set()
        self._last_seq = -1
        self._windows = WindowBlunders()
        self._self_loss = OptionalSelfLoss()
        self._stack_blunders = StackBlunders()
        self._choices = ChoiceBlunders()
        self._damage = WastedDamage()
        self._combat = CombatBlunders()
        self._native_combat = native_combat
        self._casts = {seat: dict(policy_casts=0, supported_casts=0) for seat in ('P0', 'P1')}
        self._expanded_casts = {seat: dict(policy_casts=0, supported_casts=0) for seat in self._casts}

    def prepare(self, raw, *, source, actions, seq, native_game):
        self._combat.prepare(raw, source=source, actions=actions, seq=seq, native_game=native_game)

    def observe(self, raw, *, source, actions, seq):
        if seq != self._last_seq + 1:
            raise ValueError('Nonconsecutive blunder observation frames')
        self._last_seq = seq
        self.events.extend(self._windows.advance(raw, seq, source, actions))
        loss = self._self_loss.observe(raw, source=source, actions=actions, seq=seq)
        if loss is not None:
            self.events.append(loss)
        self._added.extend(self._combat.advance(raw, source=source, actions=actions, seq=seq))
        self._added.extend(self._stack_blunders.advance(raw, seq, source, actions))
        for event in (self._choices.observe(raw, source=source, actions=actions, seq=seq),
                      self._damage.advance(raw, seq, actions)):
            if event is not None:
                self._added.append(event)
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
                if cast is None:
                    continue
                state = item.get('cast') or {}
                same_card = origin.get('card') == cast['card']
                alternate_face = (cast['action_kind'] in _FACE_CAST_ACTIONS and state.get('face') in _CAST_FACES
                                  and state.get('physical_card') and (origin.get('facts') or {}).get('name') == cast['card'])
                if not (same_card or alternate_face):
                    continue
                counts = self._expanded_casts[key[0]]
                counts['policy_casts'] += 1
                legacy = same_card and cast['action_kind'] in _ORDINARY_CAST_ACTIONS
                supported = legacy and (supported_cast(item) or supported_window_cast(item))
                if legacy:
                    old_counts = self._casts[key[0]]
                    old_counts['policy_casts'] += 1
                    old_counts['supported_casts'] += int(supported)
                counts['supported_casts'] += int(supported or supported_damage_cast(item)
                                                 or supported_stack_cast(item) or supported_effect_cast(item))
                self._windows.commit(raw, item, cast, seq)
                self._stack_blunders.commit(raw, item, cast, seq)
                self._damage.commit(raw, item, cast, seq)
                typed = classify_spell_blunder(raw, item, cast)
                if typed:
                    self._typed.append(dict(seat=key[0], card=origin['card'], turn=cast['turn'],
                                            step=cast['step'], seq=cast['seq'], commit_seq=seq,
                                            stack_id=item['id'], **typed))
                # The entry trigger belongs to the new battlefield incarnation.
                if cast['card'] == 'Awaken the Honored Dead' and ref.get('generation') is not None:
                    self._entries[key] = (ref['generation'] + 1, cast)
            elif isinstance(item['kind'], Mapping) and 'TriggeredAbility' in item['kind']:
                entry = self._entries.get(key)
                if entry is None or entry[0] != ref.get('generation') or entry[1]['turn'] != raw['turn']:
                    continue
                cast = entry[1]
                legacy = True
            else:
                continue
            match = (classify_answer(raw, item, cast) or classify_commit(raw, item, cast)) if legacy else None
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
            cast = self._pending.get((raw.get('actor'), announcing_card))
            if cast is not None:
                self._damage.target_menu(raw, actions, cast, announcing=True)
                if raw.get('decision') == 'targets' and any(a.get('kind') == 'ChooseTarget' for a in actions):
                    cast['effect_target_choices'] = tuple(a['target'] for a in raw.get('actions', ())
                                                          if a['kind'] == 'ChooseTarget')
            for action in actions:
                if action.get('kind') in _ORDINARY_CAST_ACTIONS | _FACE_CAST_ACTIONS:
                    seat, card_id = raw['actor'], action['card']
                    cast = _cast_context(raw, card_id, seat, seq)
                    if cast is not None:
                        cast['action_kind'] = action['kind']
                        self._damage.target_menu(raw, actions, cast, announcing=False)
                        if action['kind'] == 'Cast':
                            cast['effect_target_choices'] = tuple(a['target'] for a in raw.get('actions', ())
                                if a['kind'] == 'Cast' and a.get('card') == card_id and a.get('target') is not None)
                        self._pending[seat, card_id] = cast

    def result(self):
        v2 = dict(version=2, events=_unique(self.events),
                  cast_coverage={seat: counts.copy() for seat, counts in self._casts.items()})
        other = [e for e in self.events if e['kind'] not in _TYPED_FLAGS]
        return dict(version=5, events=_unique([*other, *self._typed, *self._added]),
                    cast_coverage={seat: counts.copy() for seat, counts in self._expanded_casts.items()},
                    native_combat=self._native_combat, v2=v2)
