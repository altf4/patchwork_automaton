"""Public inputs for the closed-list model. Kept separate from registration targets."""

import argparse
import time
from pathlib import Path

import numpy as np

from .data import Corpus, expand
from .schema import MAX_OBJECTS, digest, read_json, save_json


def inventories(corpus, frames):
    """Infer starting size and the multiset currently exposed by the opponent.

    This projection never indexes deck, slot, hand-label or sideboard arrays. A face-down
    object contributes to the size but its identity stays unknown.
    """
    offset = corpus.eoffset[corpus.games_for_frame[frames]] + corpus.points[frames, 0]
    events = corpus.events[offset]
    size = events[:, 5] + events[:, 7]
    rr, cc = expand(corpus.points[frames, 2])
    objects = corpus.objects[corpus.ooffset[frames][rr] + cc]
    owned = corpus.owners[objects[:, 1]]
    size += np.bincount(rr[owned], minlength=len(frames)).astype(size.dtype)
    seen = owned & (objects[:, 0] >= 4)
    known = np.zeros((len(frames), MAX_OBJECTS), np.int16)
    known[rr[seen], cc[seen]] = objects[seen, 0]
    known.sort(axis=1)
    return size, known[:, ::-1]


def prepare(pack, checkpoint, out):
    from .blind import PublicInference
    from .network import load_model
    from .train import configure

    configure(42)
    start = time.monotonic()
    c = Corpus(pack)
    model = load_model(checkpoint, c.traits, c.receipt['vocab_sha256'])
    encoder = PublicInference(model)
    out.mkdir(parents=True, exist_ok=False)
    n = len(c.points)

    def array(name, dtype, shape):
        return np.lib.format.open_memmap(out / (name + '.npy'), mode='w+', dtype=dtype, shape=shape)

    context = array('context', np.float32, (n, 192))
    size = array('size', np.int16, (n,))
    public = array('public', np.int16, (n, MAX_OBJECTS))
    for split in range(3):
        frames = np.flatnonzero(c.games[c.games_for_frame, 2] == split)
        print('encoding public split', split, len(frames), flush=True)
        z, _ = encoder.encode(c, frames, split)
        if not np.isfinite(z).all():
            raise FloatingPointError('Bad public context')
        context[frames] = z
        del z
        for i in range(0, len(frames), 8192):
            f = frames[i : i + 8192]
            size[f], public[f] = inventories(c, f)
        print('done', split, 'elapsed', round(time.monotonic() - start, 1), flush=True)
    for data in (context, size, public):
        data.flush()
    info = dict(
        pack_sha256=digest(pack / 'packed.json'),
        encoder_sha256=digest(checkpoint),
        vocab_sha256=c.receipt['vocab_sha256'],
        source_sha256=digest(Path(__file__)),
        frames=n,
        seconds=time.monotonic() - start,
        hashes={p.name: digest(p) for p in sorted(out.glob('*.npy'))},
    )
    save_json(out / 'features.json', info)
    print(info, flush=True)


class PublicData:
    def __init__(self, path, corp, verify=True):
        path = Path(path)
        self.info = read_json(path / 'features.json')
        if self.info['pack_sha256'] != digest(corp.path / 'packed.json'):
            raise ValueError('Different observation pack')
        for name in ('context', 'size', 'public'):
            p = path / (name + '.npy')
            if verify and self.info['hashes'][p.name] != digest(p):
                raise ValueError('Damaged public features')
            setattr(self, name, np.load(p, mmap_mode='r'))


def sideboards(path, corp):
    meta = read_json(path.with_suffix('.json'))
    if meta['sha256'] != digest(path) or meta['pack_sha256'] != digest(corp.path / 'packed.json'):
        raise ValueError('Different registration labels')
    with np.load(path) as d:
        return d['labels'], d['valid']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.pack, args.checkpoint, args.out)
