"""Self-contained layout shared by the extractor, learner and sampler.

Card zero is padding. Neither raw instance identifiers nor log timing are features.
A always denotes the player whose hidden cards are to be inferred.
"""

import csv
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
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
F = 5  # event index (game-relative), hand length, object count, actual slot count, flags
HAND = 1
FACE = 2
EXILE = 3
# Board rows (card, role, tapped, power, toughness). Per-role pools retain order independence.
# 1/2 battlefield, 3/4 graveyard, 5/6 exile. Odd roles are A's.
MAX_EVENTS = 512
# The original checkpoint uses only first main and end boundaries. The
# decision pack also represents physical cards on the stack by owner.
DECISION_FORMAT = 2
DECISION_EVENTS = 1024
STACK_A, STACK_B = 11, 12
MAX_POINTS = 80
MAX_UNIQUE = 48
MAX_OBJECTS = 96
MAX_SLOTS = 16
PHASES = {
    'Step_Upkeep': 1,
    'Step_Draw': 2,
    'Phase_Main1': 3,
    'Step_BeginCombat': 4,
    'Step_DeclareAttack': 5,
    'Step_DeclareBlock': 6,
    'Step_FirstStrikeDamage': 7,
    'Step_CombatDamage': 8,
    'Step_EndCombat': 9,
    'Phase_Main2': 10,
    'Step_End': 11,
    'Step_Cleanup': 12,
}
SCALE = [12, 11, 1, 20, 20, 7, 7, 60, 60, 6, 6, 5, 5, 4, 4, 10, 10, 10, 10, 6, 6, 4, 4, 4, 4, 2, 2]
assert len(SCALE) == S


def digest(path):
    with Path(path).open('rb') as f:
        return __import__('hashlib').file_digest(f, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n'
    )
    temp.replace(path)


def read_json(path):
    return orjson.loads(Path(path).read_bytes())


def catalogue(csv_path, traits_path, out):
    """Resolve all public printings through the audited refresh. No usage counts as features."""
    raw = Path(traits_path).read_bytes()
    data = orjson.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)
    traits = {v['identity']: v for v in data['cards']}
    with open(csv_path, encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    identities = sorted({row['trait_identity'] for row in rows})
    assert all(identities) and len(identities) < 32000
    names = ['<pad>', '<other>', '<face-down>', '<token>'] + identities
    lookup = {name: i for i, name in enumerate(names)}
    ids = {}
    for row in rows:
        for key in row['arena_ids'].split('|'):
            if key:
                ref = lookup[row['trait_identity']]
                if ids.setdefault(int(key), ref) != ref:
                    raise ValueError('Conflicting card mapping ' + key)
    feature_names = data['feature_names'] + ['mana_value_scaled']
    table = np.zeros((len(names), len(feature_names)), dtype=np.float32)
    for i, name in enumerate(names[4:], 4):
        table[i] = traits[name]['features'] + [min(16, traits[name]['mana_value']) / 6.0]
    if not np.isfinite(table).all():
        raise ValueError('Invalid traits')
    out = Path(out)
    np.save(out / 'traits.npy', table)
    save_json(
        out / 'vocab.json',
        dict(
            names=names,
            ids=ids,
            features=feature_names,
            traits_sha256=digest(out / 'traits.npy'),
            csv_sha256=digest(csv_path),
            source=data['manifest'],
            format=FORMAT,
        ),
    )
    return ids


def group_bucket(group, partition):
    """Split original validation by match, preserving both seats in the same bucket."""
    if partition == 0:
        return 0
    return 1 + (sha256(('belief-eval-v1/' + group).encode()).digest()[0] & 1)
