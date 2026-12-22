"""Project successive redacted RustMage observations into public model inputs.

The caller must provide the same viewer at *every* revision, including the
opponent's decisions. No handle, unredacted checkpoint, action list, response
time, randomness or other seat's observation is accepted as a feature.
"""

from collections import Counter

import numpy as np

from .position import HiddenObject, Position, UnsupportedPosition, check_position
from .schema import DECISION_EVENTS, EXILE, FACE, MAX_EVENTS, STACK_A, STACK_B

# The model encodes pregame as no event, then upkeep through cleanup as 1–12.
STEPS = {
    name: index
    for index, name in enumerate(
        (
            'Pregame',
            'Upkeep',
            'Draw',
            'Main1',
            'BeginCombat',
            'Attackers',
            'Blockers',
            'FirstStrikeDamage',
            'CombatDamage',
            'EndCombat',
            'Main2',
            'End',
            'Cleanup',
        )
    )
}
SEAT = {'P0': 1, 'P1': 2}
# Channel offsets for A and B in the order expected by the model.
CHANNEL = {'Battlefield': 0, 'Stack': 2, 'Graveyard': 4, 'Exile': 6}


def bounded(value):
    if isinstance(value, dict):
        value = value.get('value')
    return max(-1000, min(1000, int(value or 0)))


def reference(ref):
    """Public object incarnations are used only as keys for hard constraints."""
    return str(int(ref['card'])) + '/' + str(int(ref['generation']))


class RustMageObserver:
    """One instance per viewer per game. Supports the schema-227 gameplay runtime.

    Supply native observe(viewer) mappings, never an opposing submission.
    Register an atomic payment only after the game driver has validated
    its receipt. Use a new observer after restore or undo. A hard error poisons
    the current stream so an incomplete history can never be scored by mistake.
    """

    def __init__(self, viewer, names, aliases=None, *, decisions=False):
        if viewer not in SEAT:
            raise ValueError('Expected a two-player RustMage seat')
        self.viewer = viewer
        self.target = 3 - SEAT[viewer]
        self.ncards = len(names)
        self.ids = {name: i for i, name in enumerate(names) if i >= 4}
        for alias, canonical in (aliases or {}).items():
            if canonical not in self.ids or (
                alias in self.ids and self.ids[alias] != self.ids[canonical]
            ):
                raise ValueError('Ambiguous card alias')
            self.ids[alias] = self.ids[canonical]
        self.decisions = decisions
        self.events = []
        self.previous = None
        self.origins = {}
        self.phases = set()
        self.next_revision = 0
        self.last_decision = None
        self.mulligans = [0, 0]
        self.previous_bottom = None
        self.broken = False
        self.initial = None

    def _known(self, name):
        if name not in self.ids:
            raise UnsupportedPosition('Cannot reserve a card outside the vocabulary')
        return self.ids[name]

    def atomic_payment(self, *, start, steps):
        """Consume one successful driver-verified autotapper receipt.

        Only the span is public. Never feed the primitive trace, mana plan
        or the other player's private observation to the belief reader.
        The next observation must be the exact endpoint of this payment.
        """
        if (
            self.broken
            or self.last_decision != 'pay_costs'
            or type(start) is not int
            or type(steps) is not int
            or steps < 1
            or start + 1 != self.next_revision
        ):
            self.broken = True
            raise UnsupportedPosition('Invalid or out-of-sequence automatic payment')
        self.next_revision = start + steps
        self.last_decision = None

    def observe(self, raw, *, allowed=None):
        """Return a position or None. Legal type masks are keyed by card/generation.

        Masks must be derived from a visible rule or event (e.g. casting a
        face-down creature), never by querying the hidden identity.
        """
        if self.broken:
            raise UnsupportedPosition('Discard this incomplete game history')
        try:
            if raw['schema'] != 227 or raw['viewer'] != self.viewer:
                raise UnsupportedPosition('Wrong observer or untested RustMage schema')
            if raw['revision'] != self.next_revision:
                raise UnsupportedPosition('Missing, repeated or reordered observation')
            self.next_revision += 1
            self.last_decision = raw.get('decision')
            if raw['outcome'] is not None:
                self.broken = True
                return None
            if raw.get('player_control') or len(raw['players']) != 2:
                raise UnsupportedPosition('Unsupported controller or player count')
            players = raw['players']
            counts = [(int(p['hand_count']), int(p['library_count'])) for p in players]
            if any(not 0 <= v <= 1000 for sizes in counts for v in sizes):
                raise UnsupportedPosition('Invalid zone size')
            step = STEPS[raw['step']]
            if self.decisions and self.previous_bottom is not None:
                # Public hand size after each London mulligan bottom. A new
                # mulligan redraws seven, so adding all previous bottoms is wrong.
                i = self.previous_bottom
                self.mulligans[i] = max(self.mulligans[i], 7 - counts[i][0])
                self.previous_bottom = None
            if self.decisions and step == 0 and raw['decision'] == 'bottom':
                self.previous_bottom = SEAT[raw['actor']] - 1
            if self.initial is None:
                if step != 0:
                    raise UnsupportedPosition('Missing opening observation')
                self.initial = sum(counts[self.target - 1])
            if step == 0:
                return None
            return self._record(raw, players, counts, step, allowed or {})
        except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            self.broken = True
            if isinstance(exc, UnsupportedPosition):
                raise
            raise UnsupportedPosition('Malformed or unsupported redacted observation') from exc

    def _record(self, raw, players, counts, step, allowed):
        a, b = self.target - 1, SEAT[self.viewer] - 1
        turn = int(raw['turn'])
        state = [
            turn,
            step,
            int(SEAT[raw['active']] == self.target),
            bounded(players[a]['life']),
            bounded(players[b]['life']),
            counts[a][0],
            counts[b][0],
            counts[a][1],
            counts[b][1],
            *([0] * 16),
            bounded(players[a].get('mulligan_count', self.mulligans[a])),
            bounded(players[b].get('mulligan_count', self.mulligans[b])),
        ]
        board = []
        channels = [[] for _ in range(10)]
        public_keys = set()
        down = {
            reference(rec['object']): rec.get('underlying')
            for k in ('face_down_permanents', 'face_down_spells')
            for rec in raw.get(k, [])
        }
        hand_refs = {reference(rec) for rec in raw['known_hand']}
        found, fixed, hidden = set(), [], []
        blocked = {pair[0] for pair in raw.get('blocks', [])}
        blocked.update(raw.get('blocking', []))
        for obj in raw['objects']:
            zone = obj['zone']
            owner = SEAT[obj['owner']]
            key = reference(obj['reference'])
            if zone == 'Hand':
                if key in hand_refs:
                    found.add(key)
                if owner == self.target:
                    if key not in hand_refs:
                        raise UnsupportedPosition('Unverified opponent hand identity')
                    fixed.append(self._known(obj['card']))
                continue
            if zone == 'Library':
                raise UnsupportedPosition('Unmodeled library view')
            if zone not in CHANNEL or key in public_keys:
                raise UnsupportedPosition('Unknown zone or duplicate public reference')
            public_keys.add(key)
            controller = SEAT[obj['controller']]
            token = obj.get('token') is not None
            is_down = key in down or any(
                obj.get(k) for k in ('isFacedown', 'faceDown', 'face_down', 'hideInfo')
            )
            if is_down and zone not in ('Battlefield', 'Exile', 'Stack'):
                raise UnsupportedPosition('Unsupported concealed public card')
            if is_down and owner == self.target and not token and zone != 'Stack':
                self.origins.setdefault(key, len(self.events))
                known = None if down.get(key) is None else self._known(down[key])
                hidden.append((key, FACE if zone == 'Battlefield' else EXILE, known))

            # Channels track controllers on the battlefield and stack. Board
            # roles retain ownership for the inventory checks after control changes.
            side = controller if zone in ('Battlefield', 'Stack') else owner
            seat = int(side != self.target)
            cid = 2 if is_down else (3 if token else self.ids.get(obj['card'], 1))
            channels[CHANNEL[zone] + seat].append(cid)
            if zone == 'Stack':
                if self.decisions and not token and cid >= 4:
                    role = STACK_A if owner == self.target else STACK_B
                    board.append((cid, role, 0, 0, 0))
                continue

            tapped = power = toughness = 0
            if zone == 'Battlefield':
                role = 1 + seat + 6 * (owner != controller)
                tapped = int(bool(obj['tapped']))
                kinds = 1 if is_down else int(obj['kinds'])
                if kinds & 2:
                    state[9 + seat] += 1
                    state[11 + seat] += 1 - tapped
                if kinds & 1:
                    power, toughness = bounded(obj['power']), bounded(obj['toughness'])
                    state[13 + seat] += 1
                    state[15 + seat] += power
                    if obj['attacking']:
                        state[21 + seat] += 1
                        channels[8 + seat].append(cid)
                    if obj['id'] in blocked:
                        state[23 + seat] += 1
            else:
                role = (3 if zone == 'Graveyard' else 5) + seat
                state[(17 if zone == 'Graveyard' else 19) + seat] += 1
            board.append((cid, 9 + seat if token else role, tapped, power, toughness))
        if found != hand_refs or not set(down).issubset(public_keys):
            raise UnsupportedPosition('Missing visible object for a referenced card')
        top = raw['known_library_top'][self.target - 1]
        library = ((0, self._known(top['card'])),) if top is not None else ()
        # The GRU advances only on public changes. Ignore object identifiers,
        # private action menus and the order in which the engine returned cards.
        board.sort()
        areas = tuple(tuple(sorted(cards)) for cards in channels)
        public = (state, board, areas)
        if public != self.previous:
            if len(self.events) >= (DECISION_EVENTS if self.decisions else MAX_EVENTS):
                raise UnsupportedPosition('Public history exceeds the model limit')
            old = self.previous[2] if self.previous is not None else [()] * len(areas)
            changes = [
                min(Counter(now) - Counter(before), default=0) if now != before else 0
                for now, before in zip(areas, old)
            ]
            self.events.append((*state, *changes))
            self.previous = public

        if self.decisions:
            if (
                raw.get('actor') != self.viewer
                or raw['decision'] not in ('priority', 'attackers', 'blockers')
                or raw['waiting_triggers']
                or raw.get('attempt')
                or raw.get('face_down_spells')
            ):
                return None
        else:
            if step not in (3, 11) or (turn, step) in self.phases:
                return None
            self.phases.add((turn, step))
            if (
                raw['decision'] != 'priority'
                or raw['stack']
                or raw['waiting_triggers']
                or channels[2]
                or channels[3]
            ):
                return None
        length = len(self.events)
        observations = tuple(
            HiddenObject(
                key,
                kind,
                min(self.origins[key], length - 1),
                known,
                None if key not in allowed else frozenset(allowed[key]),
            )
            for key, kind, known in hidden
        )
        if set(allowed) - {o.key for o in observations}:
            raise UnsupportedPosition('Unmatched casting restriction')
        position = Position(
            np.asarray(self.events, dtype=np.int32),
            np.asarray(board, dtype=np.int32).reshape(-1, 5),
            observations,
            tuple(sorted(fixed)),
            library,
            decisions=self.decisions,
        )
        size, _, _ = check_position(position, self.ncards)
        if size != self.initial:
            raise UnsupportedPosition('Unaccounted-for physical cards')
        return position
