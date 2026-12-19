"""Recover a time-ordered public stream and a separate recording-seat answer stream.

The input to the recurrent model changes only on differences in whitelisted
public state. A private choice, prompt, timer or GRE state ID cannot advance it.
Use the same projection for either possible inference direction.
"""

import json
from collections import Counter
from dataclasses import dataclass, field

import orjson

from .schema import (
    EXILE,
    FACE,
    HAND,
    MAX_EVENTS,
    MAX_OBJECTS,
    MAX_POINTS,
    MAX_SLOTS,
    MAX_UNIQUE,
    PHASES,
    DECISION_EVENTS,
    STACK_A,
    STACK_B,
)

CARD = 'GameObjectType_Card'
PUB = 'Visibility_Public'
PRIV = 'Visibility_Private'
ZONES = ('Battlefield', 'Graveyard', 'Exile', 'Stack')
PHYSICAL = {
    CARD,
    'GameObjectType_MDFCBack',
    'GameObjectType_Omen',
    'GameObjectType_Adventure',
    'GameObjectType_SplitLeft',
    'GameObjectType_SplitRight',
    'GameObjectType_RoomLeft',
    'GameObjectType_RoomRight',
}


def blocks(log):
    """Parse GRE updates including final capture fragments with trailing text."""
    for part in log.split('[UnityCrossThreadLogger]')[1:]:
        head, _, body = part.partition('\n')
        kind = head.rstrip().rsplit(': ', 1)[-1]
        if kind not in ('GreToClientEvent', 'MatchGameRoomStateChangedEvent'):
            continue
        try:
            block = orjson.loads(body)
        except orjson.JSONDecodeError:
            try:
                block = json.JSONDecoder().raw_decode(body.lstrip())[0]
            except ValueError:
                block = None
        if (
            not isinstance(block, dict)
            and kind == 'GreToClientEvent'
            and 'gameStateMessage' not in body
        ):
            continue
        yield kind, block if isinstance(block, dict) else None


def room(block, player):
    config = (
        block.get('matchGameRoomStateChangedEvent', {})
        .get('gameRoomInfo', {})
        .get('gameRoomConfig', {})
    )
    for row in config.get('reservedPlayers', []):
        if row.get('userId') == player and row.get('systemSeatId') in (1, 2):
            return config.get('matchId'), row['systemSeatId']


def visible(o, seat):
    return o.get('visibility') == PUB or (
        o.get('visibility') == PRIV and seat in o.get('viewers', ())
    )


def face_down(o):
    return bool(o.get('isFacedown') or o.get('faceDown') or o.get('face_down'))


def mapped(o, ids):
    return ids.get(o.get('grpId'), 1)


def bounded(value):
    return max(-1000, min(1000, int(value or 0)))


def value(o, key):
    v = o.get(key, 0)
    return bounded(v.get('value', 0) if isinstance(v, dict) else v)


def physical_id(o, ids, viewer):
    if not visible(o, viewer) or o.get('hideInfo'):
        return 0
    if face_down(o) and viewer not in o.get('viewers', ()):
        return 0
    cid = mapped(o, ids)
    return cid if cid >= 4 else 0


@dataclass
class Game:
    game: int
    deck: tuple
    events: list = field(default_factory=list)
    points: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    slots: list = field(default_factory=list)


class Stream:
    def __init__(
        self, number, deck, target, viewer, ids, counters, comparison=None, *, decisions=False
    ):
        self.decisions = decisions
        self.target = target  # the opponent being modeled (A)
        self.observer = 3 - target
        self.viewer = viewer  # whose file we are reading (usually A)
        self.ids = ids
        self.counts = counters
        self.result = Game(number, tuple(sorted(deck.items())))
        self.deck = deck
        self.zones = {}
        self.zone_of = {}
        self.objects = {}
        self.players = {}
        self.turn = {}
        self.previous = None
        self.public = None
        self.areas = [()] * 10
        self.boundary_ids = []
        self.halted = False
        self.phase_samples = set()
        self.uncertain_hand = False
        self.uncertain_library = False
        self.just_drew = False
        self.last_hand = None
        self.first_single = None
        self.origins = {}
        self.comparison = comparison

    def stop(self, reason):
        if not self.halted:
            self.counts[reason] += 1
        self.halted = True

    def apply(self, msg):
        if self.halted:
            return
        full = msg.get('type') == 'GameStateType_Full'
        info = msg.get('gameInfo', {})
        if msg.get('update') == 'GameStateUpdate_Undo':
            self.stop('undo')
            # Retain only the provably earlier prefix. An undo can roll back
            # multiple messages but cannot reach before its base revision.
            result = self.result
            cutoff = msg.get('prevGameStateId') or 0
            while self.boundary_ids and self.boundary_ids[-1] >= cutoff:
                self.boundary_ids.pop()
                _, _, n, m, _ = result.points.pop()
                if n:
                    del result.objects[-n:]
                del result.slots[-m:]
                self.counts['rollback_pruned'] += 1
            return
        if info.get('stage') == 'GameStage_GameOver':
            self.stop('completed')
            return
        if self.previous is None:
            if not full or info.get('stage') != 'GameStage_Start':
                self.stop('no_full_opening')
                return
        elif msg.get('prevGameStateId') != self.previous:
            self.stop('broken_chain')
            return
        if full:
            self.zones.clear()
            self.zone_of.clear()
            self.players.clear()
            self.objects.clear()
            self.turn = {}
        self.previous = msg.get('gameStateId')
        if self.previous is None:
            self.stop('missing_state')
            return
        if msg.get('turnInfo'):
            self.turn = msg['turnInfo']
        for p in msg.get('players', ()):
            self.players[p['systemSeatNumber']] = p
        for z in msg.get('zones', ()):
            kind = z.get('type', '').removeprefix('ZoneType_')
            self.zone_of[z['zoneId']] = kind
            self.zones[
                kind, z.get('ownerSeatId') if kind in ('Hand', 'Library', 'Graveyard') else None
            ] = z
        for i in msg.get('diffDeletedInstanceIds', ()):
            self.objects.pop(i, None)
        for obj in msg.get('gameObjects', ()):
            self.objects[obj['instanceId']] = obj
        if not self.turn.get('turnNumber'):
            return
        if not full and not any(
            msg.get(k) for k in ('gameObjects', 'zones', 'players', 'turnInfo', 'annotations')
        ):
            return
        self.note_possible_reveals(msg)
        self.record()

    def note_possible_reveals(self, msg):
        # Keep the principal task conservative. Do not score a possibly revealed
        # hand until it has emptied. A library reveal can inform a later draw.
        for o in msg.get('gameObjects', ()):
            if o.get('ownerSeatId') != self.target:
                continue
            kind = self.zone_of.get(o.get('zoneId'))
            if o.get('type') == 'GameObjectType_RevealedCard' or o.get('visibility') == PUB:
                if kind in ('Hand', 'Revealed'):
                    self.uncertain_hand = True
                if kind == 'Library':
                    self.uncertain_library = True
        for a in msg.get('annotations', ()):
            typ = a.get('type', ())
            if 'AnnotationType_Shuffle' in typ and self.target in a.get('affectedIds', ()):
                self.uncertain_library = False
            if 'AnnotationType_ZoneTransfer' in typ:
                keys = {
                    d.get('key'): d.get('valueInt32', [None])[0]
                    for d in a.get('details', ())
                    if d.get('valueInt32')
                }
                if keys.get('zone_dest') == self.zones.get(('Hand', self.target), {}).get(
                    'zoneId', -1
                ):
                    if (
                        self.zone_of.get(keys.get('zone_src')) != 'Library'
                        or self.uncertain_library
                    ):
                        self.uncertain_hand = True

    def project(self, a, b, hand, lib, turn, phase):
        """Separate the public state from the private answer stream."""
        p1, p2 = self.players[a], self.players[b]
        v = (
            [
                turn,
                phase,
                int(self.turn.get('activePlayer') == a),
                bounded(p1.get('lifeTotal')),
                bounded(p2.get('lifeTotal')),
                len(hand[0]),
                len(hand[1]),
                len(lib[0]),
                len(lib[1]),
            ]
            + [0] * 16
            + [bounded(p1.get('mulliganCount')), bounded(p2.get('mulliganCount'))]
        )
        board, known, hidden = [], [], []
        areas = [[] for _ in range(10)]
        invalid = False
        for kind, owner, offset in (
            ('Battlefield', None, 0),
            ('Graveyard', a, 2),
            ('Graveyard', b, 2),
            ('Exile', None, 4),
            ('Stack', None, 6),
        ):
            z = self.zones.get((kind, owner))
            if not z:
                continue
            for i in z.get('objectInstanceIds', ()):
                obj = self.objects.get(i)
                if not obj or obj.get('zoneId') != z['zoneId']:
                    # Unidentified exile entries cannot safely be assigned to a player.
                    invalid = True
                    continue
                tp = obj.get('type')
                if tp not in PHYSICAL and tp != 'GameObjectType_Token':
                    continue
                own = obj.get('ownerSeatId', owner)
                control = obj.get('controllerSeatId', own)
                if own not in (a, b) or control not in (a, b):
                    invalid = True
                    continue
                seat = int((control if offset in (0, 6) else own) != a)
                fd = face_down(obj) or bool(obj.get('hideInfo')) or obj.get('visibility') != PUB
                token = tp == 'GameObjectType_Token'
                cid = 2 if fd else (3 if token else mapped(obj, self.ids))
                if offset == 6 and self.decisions and not token:
                    # Spell copies and triggered abilities consume no physical
                    # copy. Project only visible, actual cards on the stack.
                    if fd or cid < 4:
                        invalid = True
                    else:
                        board.append((cid, STACK_A if own == a else STACK_B, 0, 0, 0))
                if own == a and not token:
                    if fd:
                        origin = self.origins.setdefault(i, len(self.result.events))
                        # Slot identity is for label extraction only.
                        hidden.append((i, FACE if offset == 0 else EXILE, origin))
                    else:
                        known.append(cid)
                tapped = power = toughness = 0
                if offset == 0:
                    tapped = int(bool(obj.get('isTapped')))
                    if fd:
                        # Only its public shell is available. No underlying name,
                        # card traits, controller's menu or ability details.
                        land, creature = False, True
                    else:
                        types = obj.get('cardTypes', ())
                        land, creature = 'CardType_Land' in types, 'CardType_Creature' in types
                    if land:
                        v[9 + seat] += 1
                        v[11 + seat] += 1 - tapped
                    if creature:
                        power, toughness = value(obj, 'power'), value(obj, 'toughness')
                        v[13 + seat] += 1
                        v[15 + seat] += power
                        if obj.get('attackState') in (
                            'AttackState_Declared',
                            'AttackState_Attacking',
                        ):
                            v[21 + seat] += 1
                            areas[8 + seat].append(cid)
                        if obj.get('blockState') in ('BlockState_Blocking', 'BlockState_Declared'):
                            v[23 + seat] += 1
                elif offset in (2, 4):
                    v[15 + offset + seat] += 1
                areas[({0: 0, 2: 4, 4: 6, 6: 2}[offset]) + seat].append(cid)
                if offset < 6:
                    # Preserve ownership on the battlefield even under a control change.
                    role = 1 + offset + seat
                    if offset == 0 and own != control:
                        role += 6
                    if token:
                        role = 9 + seat
                    board.append((cid, role, tapped, power, toughness))
        return (
            tuple(v),
            tuple(sorted(board)),
            tuple(tuple(sorted(x)) for x in areas),
            known,
            hidden,
            invalid,
        )

    def record(self):
        a, b = self.target, self.observer
        turn = self.turn['turnNumber']
        phase = PHASES.get(self.turn.get('step') or self.turn.get('phase'))
        if not phase or not all(p in self.players for p in (a, b)):
            return
        if any((kind, p) not in self.zones for p in (a, b) for kind in ('Hand', 'Library')):
            return
        hand = [self.zones['Hand', p].get('objectInstanceIds', ()) for p in (a, b)]
        lib = [self.zones['Library', p].get('objectInstanceIds', ()) for p in (a, b)]
        v, board, areas, known, hidden, bad = self.project(a, b, hand, lib, turn, phase)
        if not hand[0]:
            self.uncertain_hand = False
        if self.last_hand != len(hand[0]):
            self.just_drew = self.last_hand == 0 and len(hand[0]) == 1
            self.first_single = turn if len(hand[0]) == 1 else None
            self.last_hand = len(hand[0])
        current = (v, board, areas)
        if self.comparison is not None:
            self.comparison[self.result.game, self.previous] = current
        if current == self.public:
            return
        self.public = current
        if len(self.result.events) >= (DECISION_EVENTS if self.decisions else MAX_EVENTS):
            self.stop('history_limit')
            return
        # Sorted multiset differences remove private identifiers and wire ordering.
        changes = []
        for j, rows in enumerate(areas):
            if rows and rows != self.areas[j]:
                new = Counter(rows)
                changes.append(min((new - Counter(self.areas[j])).keys(), default=0))
            else:
                changes.append(0)
            self.areas[j] = rows
        self.result.events.append(v + tuple(changes))
        # Sampling is driven entirely by public changes. No private prompt,
        # legal menu, or knowledge of a hand can decide the feature timestamp.
        stack = bool(self.zones.get(('Stack', None), {}).get('objectInstanceIds'))
        if self.decisions:
            # Capture the first stable state, a changed main/combat state, and
            # a response per phase. Retain the complete event prefix regardless.
            key = (turn, phase, 'response' if stack else 'first')
            if key in self.phase_samples and not stack and phase in (3, 5, 6, 10):
                key = (turn, phase, 'followup')
        elif phase in (3, 11):
            key = (turn, phase)
        else:
            return
        if key in self.phase_samples:
            return
        self.phase_samples.add(key)
        self.counts['boundaries'] += 1
        if self.comparison is not None or self.viewer != a:
            return
        if len(self.result.points) >= (DECISION_EVENTS if self.decisions else MAX_POINTS):
            self.stop('point_limit')
            return
        if bad or (stack and not self.decisions):
            self.counts['unresolved'] += 1
            return
        if self.uncertain_hand or self.uncertain_library:
            self.counts['possible_reveal'] += 1
            return
        if len(board) > MAX_OBJECTS:
            self.counts['large_board'] += 1
            return
        labels = []
        for i in hand[0]:
            o = self.objects.get(i, {})
            if o.get('zoneId') != self.zones['Hand', a]['zoneId'] or o.get('ownerSeatId') != a:
                self.counts['hand_object_gap'] += 1
                return
            labels.append(physical_id(o, self.ids, a))
        if any(x < 4 for x in labels) or any(x < 4 for x in known):
            self.counts['unmapped'] += 1
            return
        # A conservation check prevents tokens, generated cards and sideboard
        # transfers from being silently treated as copies from the starting list.
        if len(known) + len(hidden) + len(labels) + len(lib[0]) != sum(self.deck.values()):
            self.counts['size_mismatch'] += 1
            return
        slots = [(v, HAND, 0) for v in sorted(labels)]
        for i, kind, origin in hidden:
            identity = physical_id(self.objects[i], self.ids, a)
            if identity:
                slots.append((identity, kind, min(origin, len(self.result.events) - 1)))
            else:
                self.counts['hidden_unlabeled'] += 1
        if not slots or len(slots) > MAX_SLOTS:
            self.counts['empty' if not slots else 'large_hand'] += 1
            return
        if not Counter(known + [item[0] for item in slots]) <= self.deck:
            self.counts['copy_mismatch'] += 1
            return
        flags = int(self.just_drew) + 2 * int(
            self.first_single is not None and turn - self.first_single >= 2
        )
        if self.decisions:
            flags |= 4 * int(stack) + 8 * int(key[2] == 'followup')
        self.result.points.append(
            (len(self.result.events) - 1, len(labels), len(board), len(slots), flags)
        )
        self.boundary_ids.append(self.previous)
        self.result.objects.extend(board)
        self.result.slots.extend(slots)
        self.counts['hand_slots'] += len(labels)
        self.counts['face_slots'] += sum(x[1] == FACE for x in slots)
        self.counts['exile_slots'] += sum(x[1] == EXILE for x in slots)
        self.counts['kept'] += 1


def extract(doc, match_ids, ids, stats, target=None, comparison=None, *, decisions=False):
    """Consume the raw archive, matching the per-game list rather than a match-level deck."""
    decks = {
        int(x['game']): Counter(ids.get(i, 1) for i in x['deck']['mainDeck'])
        for x in doc.get('decks', ())
    }
    states = {}
    seat, match = None, None
    current = None
    for kind, block in blocks(doc['log']):
        if block is None:
            if current:
                current.stop('unreadable_block')
            continue
        if kind == 'MatchGameRoomStateChangedEvent':
            r = room(block, doc['playerId'])
            if r and not seat:
                match, seat = r
                if match not in match_ids:
                    stats['unmatched_room'] += 1
                    return None, [], decks
            elif r and r != (match, seat):
                break
            continue
        if not seat:
            continue
        for message in block.get('greToClientEvent', {}).get('greToClientMessages', ()):
            if not isinstance(message, dict):
                continue
            if message.get('systemSeatIds') and seat not in message['systemSeatIds']:
                continue
            msg = message.get('gameStateMessage')
            if not msg:
                continue
            info = msg.get('gameInfo', {})
            if info.get('matchID', match) != match:
                continue
            g = info.get('gameNumber')
            if g and g not in states:
                deck = decks.get(g)
                if not deck or 1 in deck or len(deck) > MAX_UNIQUE or sum(deck.values()) > 256:
                    stats['bad_deck'] += 1
                    states[g] = None
                else:
                    states[g] = Stream(
                        g, deck, target or seat, seat, ids, stats, comparison, decisions=decisions
                    )
            if g:
                current = states[g]
            if current:
                current.apply(msg)
    out = []
    for state in states.values():
        if not state:
            continue
        game = state.result
        if game.points:
            del game.events[game.points[-1][0] + 1 :]
            out.append(game)
    stats['rostered_games'] += len(decks)
    stats['usable_games'] += len(out)
    return seat, out, decks
