"""Load a packed corpus and explicitly separate evidence, candidate pools and answers."""

from pathlib import Path

import numpy as np

from .schema import DECISION_FORMAT, FORMAT, HAND, MAX_SLOTS, MAX_UNIQUE, digest, read_json


def offsets(lengths):
    return np.cumsum(lengths, dtype=np.int32) - lengths


def expand(lengths):
    """Rows and local columns for a contiguous ragged array."""
    row = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    col = np.arange(len(row), dtype=np.int32) - offsets(lengths)[row]
    return row, col


class Corpus:
    def __init__(self, path, verify=True):
        self.path = Path(path)
        self.receipt = read_json(self.path / 'packed.json')
        if self.receipt['version'] not in (FORMAT, DECISION_FORMAT):
            raise ValueError('Wrong packed format')
        if self.receipt['vocab_sha256'] != digest(self.path / 'vocab.json'):
            raise ValueError('Mismatched vocabulary')
        self.vocab = read_json(self.path / 'vocab.json')
        if self.vocab['traits_sha256'] != digest(self.path / 'traits.npy'):
            raise ValueError('Mismatched card traits')
        self.names = self.vocab['names']
        self.traits = np.load(self.path / 'traits.npy')
        for k, sha in self.receipt['hashes'].items():
            file = self.path / (k + '.npy')
            if verify and sha != digest(file):
                raise ValueError('Bad checksum ' + k)
            setattr(self, k, np.load(file, mmap_mode='r'))
        self.eoffset = offsets(self.games[:, 4])
        self.foffset = offsets(self.games[:, 5])
        self.ooffset = offsets(self.points[:, 2])
        self.qoffset = offsets(self.points[:, 3])
        self.games_for_frame = np.repeat(
            np.arange(len(self.games), dtype=np.int32), self.games[:, 5]
        )
        self.decks_dense = np.zeros((len(self.games), MAX_UNIQUE, 2), np.int16)
        self.decks_dense[expand(self.games[:, 6])] = self.decks
        self.owners = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0], bool)
        if self.receipt['version'] == DECISION_FORMAT:
            self.owners = np.r_[self.owners, True, False]
        self.splits = [np.flatnonzero(self.games[:, 2] == s).astype(np.int32) for s in range(3)]
        groups = [np.unique(self.games[idx, 1]) for idx in self.splits]
        if sum(map(len, groups)) != len(np.unique(self.games[:, 1])):
            raise ValueError('Match shared by partitions')

    def pools_and_targets(self, frames):
        """Deck counts minus only publicly visible A-owned physical cards.

        This uses a verified list for supervised training. Deployment supplies
        sampled lists. Neither list nor labels enter the history encoder.
        """
        info = self.points[frames]
        cards = self.decks_dense[self.games_for_frame[frames]]
        ids = cards[:, :, 0]
        pool = cards[:, :, 1].copy()
        r, c = expand(info[:, 2])
        objects = self.objects[self.ooffset[frames][r] + c]
        keep = self.owners[objects[:, 1]] & (objects[:, 0] >= 4)
        rr = r[keep]
        found = ids[rr] == objects[keep, :1]
        if not found.any(1).all():
            raise ValueError('Public evidence outside starting list')
        np.subtract.at(pool, (rr, found.argmax(1)), 1)
        if np.any(pool < 0):
            raise ValueError('Negative inventory')
        slots = np.zeros((len(frames), MAX_SLOTS, 3), np.int16)
        r, c = expand(info[:, 3])
        labels = self.slots[self.qoffset[frames][r] + c]
        matched = ids[r] == labels[:, :1]
        if not matched.any(1).all():
            raise ValueError('Outside-deck target')
        idx = matched.argmax(1)
        slots[r, c, 0] = idx
        slots[r, c, 1:] = labels[:, 1:]
        verify = pool.copy()
        np.subtract.at(verify, (r, idx), 1)
        if np.any(verify < 0):
            raise ValueError('Copy limit exceeded')
        if not np.array_equal((slots[:, :, 1] == HAND).sum(1), info[:, 1]):
            raise ValueError('Incorrect hand size')
        return pool, slots

    def prepare(self):
        n = len(self.points)
        self.pools = np.empty((n, MAX_UNIQUE), np.int16)
        self.answers = np.empty((n, MAX_SLOTS, 3), np.int16)
        for start in range(0, n, 32768):
            frames = np.arange(start, min(start + 32768, n))
            pool, slots = self.pools_and_targets(frames)
            self.pools[start : start + len(frames)] = pool
            self.answers[start : start + len(frames)] = slots

    def batches(self, split, batch_size, rng=None, only=None):
        """Length buckets, shuffled both within and across buckets during training."""
        games = self.splits[split] if only is None else np.asarray(only, dtype=np.int32)
        lengths = self.games[games, 4]
        groups = np.searchsorted([48, 80, 112, 144, 192, 256, 336, 416, 512], lengths)
        chunks = []
        for i in np.unique(groups):
            subset = games[groups == i].copy()
            if rng is not None:
                rng.shuffle(subset)
            size = min(
                batch_size, max(24, int(batch_size * 155 / max(1, lengths[groups == i].max())))
            )
            chunks.extend(subset[j : j + size] for j in range(0, len(subset), size))
        if rng is not None:
            rng.shuffle(chunks)
        for ix in chunks:
            qrow, local = expand(self.games[ix, 5])
            frames = self.foffset[ix][qrow] + local
            orow, ocol = expand(self.points[frames, 2])
            board = self.ooffset[frames][orow] + ocol
            yield dict(
                g=ix,
                f=frames,
                gi=qrow,
                oi=orow,
                o=board,
                length=np.int32(self.games[ix, 4].max()),
                slots=np.int32(self.points[frames, 3].max()),
                unique=np.int32(self.games[ix, 6].max()),
            )

    def evidence(self, frames):
        """List-agnostic observed histogram used for blind deck retrieval."""
        r, c = expand(self.points[frames, 2])
        objects = self.objects[self.ooffset[frames][r] + c]
        keep = self.owners[objects[:, 1]] & (objects[:, 0] >= 4)
        known = [[] for _ in range(len(frames))]
        for k, card in zip(r[keep], objects[keep, 0]):
            known[k].append(int(card))
        return [tuple(sorted(row)) for row in known]
