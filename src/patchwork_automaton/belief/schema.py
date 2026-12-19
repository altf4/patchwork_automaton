"""Public observations for the opponent model. A is the target and B is the observer."""

import hashlib
import json
from pathlib import Path

import orjson

FORMAT = 1
# Numpy row layouts. Integer counts are stored without scaling.
STATE = (
    'turn phase active life_a life_b hand_a hand_b library_a library_b '
    'lands_a lands_b open_a open_b creatures_a creatures_b power_a power_b '
    'grave_a grave_b exile_a exile_b attack_a attack_b block_a block_b '
    'mulls_a mulls_b'
).split()
CHANNELS = 'play_a play_b stack_a stack_b grave_a grave_b exile_a exile_b attack_a attack_b'.split()
# Event = current state + the first changed card in each public event channel.
S = len(STATE)
E = S + len(CHANNELS)
HAND = 1
FACE = 2
EXILE = 3
# Board rows (card, role, tapped, power, toughness). Per-role pools retain order independence.
# 1/2 battlefield, 3/4 graveyard, 5/6 exile. Odd roles are A's.
MAX_EVENTS = 512
# Decision observations also represent physical cards on the stack by owner.
DECISION_EVENTS = 1024
STACK_A, STACK_B = 11, 12
MAX_UNIQUE = 48
MAX_OBJECTS = 96
MAX_SLOTS = 16
SCALE = [12, 11, 1, 20, 20, 7, 7, 60, 60, 6, 6, 5, 5, 4, 4, 10, 10, 10, 10, 6, 6, 4, 4, 4, 4, 2, 2]
assert len(SCALE) == S


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n'
    )
    temp.replace(path)


def read_json(path):
    return orjson.loads(Path(path).read_bytes())
