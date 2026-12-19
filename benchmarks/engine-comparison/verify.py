"""Independent expected outcomes for the deliberately small benchmark workload."""
import argparse
import collections
import json
from pathlib import Path

NAMES = ['Mountain', 'Lightning Bolt', 'Goblin Piker', 'Hill Giant']
MASK = (1 << 64) - 1

def draw_order(seed, seat):
    state = seed ^ (0x7261797472616365 + seat * 977)
    def next_u64():
        nonlocal state
        state = (state + 0x9e3779b97f4a7c15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
        return z ^ (z >> 31)
    cards = [0] * 24 + [1] * 20 + [2] * 12 + [3] * 4
    for i in range(59, 0, -1):
        bound = i + 1
        threshold = ((-bound) & MASK) % bound
        while True:
            x = next_u64()
            if x >= threshold:
                break
        j = x % bound
        cards[i], cards[j] = cards[j], cards[i]
    return cards

def reference(seed):
    decks = [draw_order(seed, seat) for seat in range(2)]
    hand = [collections.Counter(d[:7]) for d in decks]
    opening = [sorted(NAMES[c] for c in d[:7]) for d in decks]
    pos, lands, life, creatures, trace = [7, 7], [0, 0], [20, 20], [[], []], []
    def event(turn, seat, kind, card):
        trace.append([turn, seat, kind + ':' + NAMES[card]])
    for turn in range(1, 1000):
        seat = (seed % 2 + turn - 1) % 2
        other = 1 - seat
        if turn != 1:
            if pos[seat] == 60:
                return dict(seed=seed, winner=other, turn=turn, life=life, opening_hands=opening, semantic_trace=trace)
            hand[seat][decks[seat][pos[seat]]] += 1
            pos[seat] += 1
        if hand[seat][0]:
            hand[seat][0] -= 1
            lands[seat] += 1
            event(turn, seat, 'land', 0)
        mana = lands[seat]
        for card, cost in [(1, 1), (2, 2), (3, 4)]:
            while hand[seat][card] and mana >= cost:
                hand[seat][card] -= 1
                mana -= cost
                event(turn, seat, 'cast', card)
                if card == 1:
                    life[other] -= 3
                    if life[other] <= 0:
                        return dict(seed=seed, winner=seat, turn=turn, life=life, opening_hands=opening, semantic_trace=trace)
                else:
                    creatures[seat].append((card, turn))
        for card, entered in creatures[seat]:
            if entered < turn:
                event(turn, seat, 'attack', card)
        life[other] -= sum(2 if c == 2 else 3 for c, entered in creatures[seat] if entered < turn)
        if life[other] <= 0:
            return dict(seed=seed, winner=seat, turn=turn, life=life, opening_hands=opening, semantic_trace=trace)
        for card in [0, 1, 3, 2]:
            while hand[seat][card] and sum(hand[seat].values()) > 7:
                hand[seat][card] -= 1
                event(turn, seat, 'discard', card)
    raise AssertionError('Reference game failed to terminate')

def normalize_trace(trace):
    # A declaration may be one atomic action or individual choices. Creature
    # ordering within the same all-attacker declaration has no rules effect.
    out, group = [], []
    for event in trace:
        if event[2].startswith('attack:'):
            if group and group[-1][:2] != event[:2]:
                out.extend(sorted(group)); group = []
            group.append(event)
        else:
            out.extend(sorted(group)); group = []
            out.append(event)
    return out + sorted(group)

def verify(data):
    for row in data['records']:
        expected = reference(row['seed'])
        for key in ['winner', 'turn', 'life', 'opening_hands']:
            assert row[key] == expected[key], (data['engine'], row['seed'], key, row[key], expected[key])
        if data['trace_enabled']:
            assert normalize_trace(row['semantic_trace']) == normalize_trace(expected['semantic_trace']), (
                data['engine'], row['seed'], 'trace', row['semantic_trace'], expected['semantic_trace'])
    assert len(data['records']) == data['games']
    return {'engine': data['engine'], 'games_verified': data['games'], 'traces_verified': data['trace_enabled']}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+', type=Path)
    args = p.parse_args()
    for path in args.files:
        print(json.dumps({'file': str(path), **verify(json.loads(path.read_text()))}))
