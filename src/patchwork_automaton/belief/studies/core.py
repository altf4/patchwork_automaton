"""Shared evidence, vocabulary and immutable checkpoint inputs for the six trials."""

import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..data import Corpus, expand
from ..deck_data import PublicData
from ..hands import ROLES
from ..network import load_model
from ..retrieval import Catalog
from ..schema import MAX_SLOTS, digest, read_json, save_json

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


class Inputs:
    """Caches public tensors separately. Targets are assembled only for loss and scoring."""

    def __init__(self, verify=True):
        self.root = Path(os.environ['B'])
        self.directory = Path(os.environ['D']) / 'features'
        self.path = self.root / 'models/run1/history/best.npz'
        self.catalog_path = self.root / 'analysis/catalog.npz'
        self.c = c = Corpus(self.root / 'pack', verify=verify)
        self.public = PublicData(self.directory, c, verify=verify)
        self.vocab = c.receipt['vocab_sha256']
        if (
            c.receipt['split_sha256'] != PARTITION
            or digest(self.path) != BASE_HASH
            or self.public.info['encoder_sha256'] != BASE_HASH
        ):
            raise ValueError('Different data split or frozen public encoder')
        self.model = m = load_model(self.path, c.traits, self.vocab)
        m.trainable = False
        self.cards = m.cards()
        self.role = named_roles(c)
        self.cost = np.rint(6 * traits(c, 'mana_value_scaled')).astype(np.int32)
        self.land = traits(c, 'type.land') > 0
        self.kind = np.select(
            [
                self.land,
                traits(c, 'type.creature') > 0,
                traits(c, 'type.instant') > 0,
                traits(c, 'type.sorcery') > 0,
            ],
            [1, 2, 3, 4],
            default=5,
        ).astype(np.int32)
        self.kind[:4] = 0
        self.split = c.games[c.games_for_frame, 2]
        self.starts = c.eoffset[c.games_for_frame]
        self.now = (self.starts + c.points[:, 0]).astype(np.int32)
        self.meta = dict(
            split=PARTITION,
            pack=digest(c.path / 'packed.json'),
            vocab=self.vocab,
            encoder=BASE_HASH,
            public=digest(self.directory / 'features.json'),
            catalog=digest(self.catalog_path),
        )
        self._cat = None

    @property
    def catalog(self):
        if self._cat is None:
            self._cat = Catalog.load(self.catalog_path, self.vocab)
        return self._cat

    def eligible(self, split):
        return np.flatnonzero((self.split == split) & (self.c.points[:, 1] > 0)).astype(np.int32)

    def truth(self, frames):
        """Sorted name IDs, with zeros for padding. No card-instance labels."""
        c = self.c
        sizes = c.points[frames, 1]
        row, col = expand(sizes)
        a = c.slots[c.qoffset[frames][row] + col]
        if np.any(a[:, 1] != 1):
            raise ValueError('Expected only hand rows')
        y = np.zeros((len(frames), MAX_SLOTS), np.int32)
        y[row, col] = a[:, 0]
        return y


def source_hashes():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


class Trial:
    def __init__(self, out, inputs, name, net, seed, options, selection):
        self.start = time.monotonic()
        self.path = Path(out)
        self.path.mkdir(parents=True, exist_ok=False)
        self.name, self.meta = name, inputs.meta
        self.options = options
        self.best = np.inf
        self.selected = None
        self.rows = []
        params = int(sum(np.prod(a.shape) for a in net.trainable_weights))
        protocol = dict(
            arm=name,
            params=params,
            seed=seed,
            options=options,
            inputs=self.meta,
            candidate_selection=selection,
            tensorflow=tf.__version__,
            numpy=np.__version__,
            source=source_hashes(),
            device=tf.config.experimental.get_device_details(
                tf.config.list_physical_devices('GPU')[0]
            ).get('device_name'),
        )
        save_json(self.path / 'protocol.json', protocol)
        print('START', name, 'params', params, options, flush=True)

    def epoch(self, net, epoch, score, train, validation):
        if not np.isfinite(score):
            raise FloatingPointError('Non-finite validation score')
        row = dict(
            epoch=epoch,
            seconds=time.monotonic() - self.start,
            train=train,
            validation=validation,
            score=float(score),
        )
        self.rows.append(row)
        save_json(self.path / 'epochs.json', self.rows)
        if score < self.best:
            self.best, self.selected = float(score), epoch
            path = self.path / 'best.npz'
            with path.with_suffix('.part').open('wb') as tmp:
                np.savez(tmp, *net.get_weights())
            path.with_suffix('.part').replace(path)
            save_json(
                self.path / 'best.json',
                dict(
                    arm=self.name,
                    epoch=epoch,
                    inputs=self.meta,
                    options=self.options,
                    sha256=digest(path),
                ),
            )
        print(
            'EPOCH',
            self.name,
            epoch,
            'validation',
            validation,
            'train',
            train,
            'selected',
            self.selected,
            'elapsed',
            round(row['seconds'], 1),
            flush=True,
        )

    def finish(self, net, check):
        load_weights(self.path, net, self.meta, self.name)
        score = float(check(net))
        np.testing.assert_allclose(self.best, score, rtol=1e-5, atol=1e-6)
        result = dict(
            arm=self.name,
            selected=self.selected,
            validation=self.best,
            reloaded=score,
            seconds=time.monotonic() - self.start,
            hash=digest(self.path / 'best.npz'),
            peak_bytes=tf.config.experimental.get_memory_info('GPU:0')['peak'],
        )
        save_json(self.path / 'result.json', result)
        print('DONE', result, flush=True)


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
