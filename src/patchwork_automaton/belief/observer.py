"""Project successive redacted RustMage observations onto the replay schema.

The caller must provide the same viewer at *every* revision, including the
opponent's decisions. No handle, unredacted checkpoint, action list, response
time, randomness or other seat's observation is accepted as a feature.
"""

from collections import Counter

import numpy as np

from .sampler import HiddenObject, Position, UnsupportedPosition, check_position
from .schema import EXILE, FACE, MAX_EVENTS
from .timeline import CARD, PRIV, PUB, Stream, face_down

STEPS = dict(
    zip(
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
        ),
        (
            None,
            'Step_Upkeep',
            'Step_Draw',
            'Phase_Main1',
            'Step_BeginCombat',
            'Step_DeclareAttack',
            'Step_DeclareBlock',
            'Step_FirstStrikeDamage',
            'Step_CombatDamage',
            'Step_EndCombat',
            'Phase_Main2',
            'Step_End',
            'Step_Cleanup',
        ),
    )
)
SEAT = {'P0': 1, 'P1': 2}


def reference(ref):
    """Public object incarnations are used only as keys for hard constraints."""
    return str(int(ref['card'])) + '/' + str(int(ref['generation']))


class RustMageObserver:
    """One instance per viewer per game. Supports the schema-227 gameplay runtime.

    Supply a sequence of native observe(viewer) mappings, never the acting
    player's submission payload. Use a new observer after restore or undo.
    Position is emitted at most once per eligible phase. A hard error poisons
    the current stream so an incomplete history can never be scored by mistake.
    """

    def __init__(self, viewer, names, aliases=None):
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
        self.stream = Stream(1, Counter(), self.target, SEAT[viewer], self.ids, Counter())
        self.next_revision = 0
        self.broken = False
        self.initial = None

    def _known(self, name):
        if name not in self.ids:
            raise UnsupportedPosition('Cannot reserve a card outside the vocabulary')
        return self.ids[name]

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
            if self.initial is None:
                if step is not None:
                    raise UnsupportedPosition('Missing opening observation')
                self.initial = sum(counts[self.target - 1])
            if step is None:
                return None
            return self._record(raw, players, counts, step, allowed or {})
        except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            self.broken = True
            if isinstance(exc, UnsupportedPosition):
                raise
            raise UnsupportedPosition('Malformed or unsupported redacted observation') from exc

    def _record(self, raw, players, counts, step, allowed):
        s = self.stream
        t = int(raw['turn'])
        s.turn = dict(turnNumber=t, step=step, activePlayer=SEAT[raw['active']])
        s.zones.clear()
        s.objects.clear()
        for i, (player, (hand, library)) in enumerate(zip(players, counts), 1):
            s.players[i] = dict(
                lifeTotal=player['life'], mulliganCount=player.get('mulligan_count', 0)
            )
            for area, n in [('Hand', hand), ('Library', library)]:
                # Only lengths are needed for private zones.
                s.zones[area, i] = dict(objectInstanceIds=range(n))
        for zone_id, key in enumerate(
            [
                ('Battlefield', None),
                ('Graveyard', 1),
                ('Graveyard', 2),
                ('Exile', None),
                ('Stack', None),
            ],
            1,
        ):
            s.zones[key] = dict(zoneId=zone_id, objectInstanceIds=[])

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
            area = s.zones.get((zone, owner if zone == 'Graveyard' else None))
            if not area or key in s.objects:
                raise UnsupportedPosition('Unknown zone or duplicate public reference')
            controller = SEAT[obj['controller']]
            token = obj.get('token') is not None
            is_down = key in down or face_down(obj) or bool(obj.get('hideInfo'))
            if is_down and zone not in ('Battlefield', 'Exile', 'Stack'):
                raise UnsupportedPosition('Unsupported concealed public card')
            if is_down and owner == self.target and not token and zone != 'Stack':
                known = None if down.get(key) is None else self._known(down[key])
                hidden.append((key, FACE if zone == 'Battlefield' else EXILE, known))
            kinds = int(obj['kinds']) if not is_down else 1
            types = [
                name
                for bit, name in [(1, 'CardType_Creature'), (2, 'CardType_Land')]
                if kinds & bit
            ]
            area['objectInstanceIds'].append(key)
            s.objects[key] = dict(
                type='GameObjectType_Token' if token else CARD,
                grpId=None if is_down or token else obj['card'],
                ownerSeatId=owner,
                controllerSeatId=controller,
                zoneId=area['zoneId'],
                cardTypes=types,
                visibility=PRIV if is_down else PUB,
                isFacedown=is_down,
                isTapped=bool(obj['tapped']),
                power=obj['power'],
                toughness=obj['toughness'],
                attackState='AttackState_Attacking' if obj['attacking'] else None,
                blockState='BlockState_Blocking' if obj['id'] in blocked else None,
            )
        if found != hand_refs or not set(down).issubset(s.objects):
            raise UnsupportedPosition('Missing visible object for a referenced card')
        top = raw['known_library_top'][self.target - 1]
        library = ((0, self._known(top['card'])),) if top is not None else ()
        samples = len(s.phase_samples)
        # Use the identical replay projection and event deduplication. The
        # viewer is B, so Stream.record cannot run any label extraction.
        s.record()
        if s.halted or len(s.result.events) > MAX_EVENTS:
            raise UnsupportedPosition('Public history exceeds training limit')
        if len(s.phase_samples) == samples:
            return None
        if (
            raw['decision'] != 'priority'
            or raw['stack']
            or raw['waiting_triggers']
            or s.zones['Stack', None]['objectInstanceIds']
        ):
            return None
        length = len(s.result.events)
        observations = tuple(
            HiddenObject(
                key,
                kind,
                min(s.origins[key], length - 1),
                known,
                None if key not in allowed else frozenset(allowed[key]),
            )
            for key, kind, known in hidden
        )
        if set(allowed) - {o.key for o in observations}:
            raise UnsupportedPosition('Unmatched casting restriction')
        position = Position(
            np.asarray(s.result.events, dtype=np.int32),
            np.asarray(s.public[1], dtype=np.int32).reshape(-1, 5),
            observations,
            tuple(sorted(fixed)),
            library,
        )
        size, _, _ = check_position(position, self.ncards)
        if size != self.initial:
            raise UnsupportedPosition('Unaccounted-for physical cards')
        return position
