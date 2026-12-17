"""Adapt the original joint model to decision prefixes and recalibrate on whole matches."""

import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np

from ..data import Corpus
from ..deck_data import inventories
from ..recognition.data import Dataset, metadata, own_side
from ..recognition.public import OUR, PAST, WINDOW, stream
from ..schema import DECISION_FORMAT, MAX_OBJECTS, digest, save_json
from ..studies.core import PARTITION


class DecisionData(Dataset):
    """Use the same public features as the live client with no cross-game memory."""

    def __init__(self, pack, audit, cache):
        self.c = c = Corpus(pack)
        if c.receipt['version'] != DECISION_FORMAT or c.receipt['split_sha256'] != PARTITION:
            raise ValueError('Use decision prefixes with the frozen match partition')
        self.folder = cache
        cache.mkdir(exist_ok=True, parents=True)
        self.labels, sources = metadata(c, audit)
        self.info = dict(
            version=DECISION_FORMAT,
            pack=digest(pack / 'packed.json'),
            vocab=c.receipt['vocab_sha256'],
            partition=PARTITION,
            audit=sources,
            history=False,
            validation='4 time strata, seed 42',
            projection={
                name: digest(Path(__file__).parent.parent / name)
                for name in (
                    'deck_data.py',
                    'recognition/public.py',
                    'recognition/data.py',
                    'shared/decisions.py',
                )
            },
        )
        receipt = cache / 'inputs.json'
        save_json(receipt, self.info)
        self.hash = digest(receipt)
        self.game = c.games_for_frame
        self.at = c.eoffset[self.game] + c.points[:, 0]
        self.g, self.split = c.games, c.games[:, 2]
        self.land = c.traits[:, c.vocab['features'].index('type.land')] > 0
        n = len(c.points)
        self.seq = np.empty((n, WINDOW, 3), np.int16)
        self.our = np.empty((n, OUR), np.int16)
        self.earlier = np.zeros((len(c.games), 2, PAST), np.int16)
        self.p = SimpleNamespace(
            size=np.empty(n, np.int16), public=np.empty((n, MAX_OBJECTS), np.int16)
        )
        print('PREFIXES', len(c.games), n, flush=True)
        for low in range(0, len(c.games), 2048):
            up = min(len(c.games), low + 2048)
            f0 = c.foffset[low]
            f1 = c.foffset[up] if up < len(c.games) else n
            f = np.arange(f0, f1, dtype=np.int32)
            initial = c.eoffset[low]
            last = c.eoffset[up] if up < len(c.games) else len(c.events)
            starts = c.eoffset[self.game[f]] - initial
            self.seq[f0:f1] = stream(c.events[initial:last], starts + c.points[f, 0], starts)
            self.our[f0:f1] = own_side(c, f)[:, :OUR]
            self.p.size[f0:f1], self.p.public[f0:f1] = inventories(c, f)
            np.testing.assert_array_equal(
                self.p.size[f], c.decks_dense[low:up, :, 1].sum(1)[self.game[f] - low]
            )
            if low % 32768 == 0:
                print('PROJECTED', up, flush=True)

    def validation(self, games):
        if np.any(self.split[games] != 1):
            raise ValueError('Validation only')
        from .train import PrefixSchedule

        return PrefixSchedule(self.c, games, 4, np.random.default_rng(42)).select(1)

    def decision_panel(self, split):
        if split not in (1, 2):
            raise ValueError('Held-out matches only')
        f = np.flatnonzero((self.split[self.game] == split) & (self.c.points[:, 1] > 0)).astype(
            np.int32
        )
        shuffled = np.random.default_rng(42).permutation(f)
        _, take = np.unique(self.g[self.game[shuffled], 1], return_index=True)
        panel = shuffled[take]
        root = self.folder / ('val' if split == 1 else 'test')
        root.mkdir(exist_ok=True)
        np.save(root / 'frames.npy', panel)
        return root, panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('pack', 'audit', 'initial', 'root'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--stage', choices=('fit', 'calibrate'), required=True)
    p.add_argument('--lr', type=float, default=0.00022)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch', type=int, default=192)
    p.add_argument('--cap', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    d = DecisionData(args.pack, args.audit, args.root / 'projection')
    args.out = args.root / 'fit'
    if args.stage == 'fit':
        from .train import fit

        fit(args, decisions=d, initial=args.initial / 'fit')
        for name in ('traits.npy', 'vocab.json'):
            if digest(args.initial / name) != digest(args.pack / name):
                raise ValueError('Wrong vocabulary or traits')
            shutil.copyfile(args.pack / name, args.root / name)
        # Retain the exact population prior from the training fold.
        shutil.copytree(args.initial / 'lists', args.root / 'lists')
    else:
        from .predict import JointPredictor
        from .calibrate import fit
        from ..train import configure

        configure(42)
        reader = JointPredictor.load(args.out, args.root / 'lists', d.c.traits, d.info['vocab'])
        fit(d, reader, args.root / 'calibration.json', batch=args.batch)


if __name__ == '__main__':
    main()
