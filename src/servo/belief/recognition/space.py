"""A coordinate means 'at least this many copies of this name', never a card instance."""

from pathlib import Path
import numpy as np

from ..schema import digest, read_json, save_json


def ordinals(cards):
    # Nonzero duplicates in a sorted multiset occupy consecutive positions.
    at = np.arange(cards.shape[1], dtype=np.int32)[None, :]
    change = cards != np.pad(cards[:, :-1], ((0, 0), (1, 0)))
    return at - np.maximum.accumulate(np.where(change, at, 0), axis=1) + 1


def unpack(decks, width=None):
    total = decks[:, :, 1].sum(1, dtype=np.int32)
    width = int(total.max()) if width is None else width
    if np.any(total > width):
        raise ValueError('Deck exceeds output width')
    out = np.zeros((len(decks), width), np.int16)
    for start in range(0, len(decks), 8192):
        part = decks[start : start + 8192]
        n = total[start : start + 8192]
        row = np.repeat(np.arange(len(n), dtype=np.int32), n)
        pos = np.arange(len(row)) - np.repeat(n.cumsum() - n, n)
        out[row + start, pos] = np.repeat(part[:, :, 0].ravel(), part[:, :, 1].ravel())
    return out


class Space:
    def __init__(self, caps, labels, odds):
        self.caps = np.asarray(caps, dtype=np.int32)
        self.labels = list(labels)
        self.offset = np.cumsum(self.caps, dtype=np.int32) - self.caps
        self.name = np.repeat(np.arange(len(self.caps), dtype=np.int32), self.caps)
        self.k = np.arange(len(self.name)) - self.offset[self.name] + 1
        self.odds = np.asarray(odds, np.float32)
        self.width = len(self.name)
        self.groups = [
            self.offset[self.caps == r, None] + np.arange(r) for r in np.unique(self.caps) if r >= 2
        ]
        if (
            not self.width
            or self.width != len(self.odds)
            or np.any(self.caps[:4])
            or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError('Invalid output coordinates')

    def index(self, sorted_cards):
        k = ordinals(sorted_cards)
        return np.where(
            (sorted_cards > 0) & (k <= self.caps[sorted_cards]),
            self.offset[sorted_cards] + k - 1,
            -1,
        ).astype(np.int32)

    def save(self, folder, vocab):
        folder = Path(folder)
        np.savez(folder / 'space.npz', caps=self.caps, odds=self.odds)
        save_json(
            folder / 'space.json',
            dict(family=self.labels, sha256=digest(folder / 'space.npz'), vocab=vocab),
        )

    @classmethod
    def load(cls, folder, vocab):
        folder = Path(folder)
        meta = read_json(folder / 'space.json')
        if meta['vocab'] != vocab or digest(folder / 'space.npz') != meta['sha256']:
            raise ValueError('Different vocabulary or inventory')
        with np.load(folder / 'space.npz') as f:
            return cls(f['caps'], meta['family'], f['odds'])
