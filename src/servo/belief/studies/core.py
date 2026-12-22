"""Vocabulary and checkpoint support for the optional opponent models."""

from pathlib import Path

import numpy as np

from ..schema import digest, read_json

ROLES = {
    'burn': [
        'Lightning Strike',
        'Lightning Helix',
        'Burst Lightning',
        'Boltwave',
        'Boros Charm',
        'Shock',
    ],
    'counters': ['No More Lies', 'Three Steps Ahead', 'Spell Pierce', 'Negate', 'Essence Scatter'],
    'sweepers': [
        'Day of Judgment',
        'Deadly Cover-Up',
        'Split Up',
        'Ultima',
        'Pyroclasm',
        'Fumigate',
    ],
}
REMOVAL = [
    'Erode',
    'Bitter Triumph',
    'Shoot the Sheriff',
    'Requiting Hex',
    'Pyrrhic Strike',
    'Seam Rip',
    'Sheltered by Ghosts',
]
TASKS = {**ROLES, 'removal': REMOVAL}
CATEGORIES = [
    'type.land',
    'type.creature',
    'type.instant',
    'effect.counter_spell',
    'effect.destroy',
    'effect.damage',
]
ROLE_NAMES = [*TASKS, *CATEGORIES]
BASE_HASH = 'ae6387765ee28e4b7a4cbbf9f7534d53985529ced80f77ba88fc0aa417415968'
PARTITION = '7951be75eb95926bdfdfbdb43a54f4fc0f9004d0e5b4be9fa06ee42c8a24f181'


def traits(c, name):
    return c.traits[:, c.vocab['features'].index(name)]


def named_roles(c):
    fields = [
        np.isin(np.arange(len(c.names)), [c.names.index(q) for q in names])
        for names in TASKS.values()
    ]
    return np.stack(fields + [traits(c, name) > 0 for name in CATEGORIES], axis=1).astype(
        np.float32
    )


def load_weights(folder, net, inputs, arm):
    folder = Path(folder)
    meta = read_json(folder / 'best.json')
    if (
        meta['inputs'] != inputs
        or meta['arm'] != arm
        or meta['sha256'] != digest(folder / 'best.npz')
    ):
        raise ValueError('Incompatible checkpoint')
    with np.load(folder / 'best.npz') as weights:
        net.set_weights([weights[f'arr_{j}'] for j in range(len(weights.files))])
    return meta
