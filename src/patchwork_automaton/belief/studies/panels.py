"""Public candidates and the original, reproducible ordinary-hand benchmark."""

from pathlib import Path

import numpy as np

from ..blind import Panel
from ..hands import select
from ..schema import digest


def get_panel(inputs, split, train_path=Path('panel')):
    path = [train_path, inputs.root / 'analysis/validation', inputs.root / 'analysis/test'][split]
    panel = Panel(path, inputs.c, inputs.catalog)
    if panel.split != split or (split and panel.info['limit'] != 64):
        raise ValueError('Wrong panel')
    if split == 0:
        if (
            panel.info['catalog'] != inputs.meta['catalog']
            or panel.info['features_sha256'] != inputs.meta['public']
        ):
            raise ValueError('Wrong cross-fitted candidates')
        for name, value in panel.info['hashes'].items():
            if digest(path / (name + '.npy')) != value:
                raise ValueError('Training panel changed')
    return panel


def selected(inputs, panel, count=None):
    limit = (8192 if panel.split == 1 else 12000) if count is None else count
    return select(inputs.c, panel, limit, 217 + panel.split)


def slice_panel(panel, indices):
    width = panel.info['limit']
    col = np.arange(width)[None, :]
    valid = col < panel.lengths[indices, None]
    row = panel.start[indices, None] + col
    row = np.where(valid, row, panel.start[indices, None])
    return dict(
        index=panel.deck[row].astype(np.int32),
        pool=panel.remaining[row].astype(np.float32),
        prior=panel.prior[row].astype(np.float32),
        log=panel.log[row].astype(np.float32),
        valid=valid,
    )
