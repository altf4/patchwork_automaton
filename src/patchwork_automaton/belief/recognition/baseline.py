"""Run the previous 64-list ranker on exactly the same prefixes as the new readers."""

from pathlib import Path
import os
import numpy as np
import tensorflow as tf

from ..blind import Panel
from ..schema import S, digest
from ..studies.panels import slice_panel
from ..studies.ranked_hands import RankedHands
from .posterior import Distribution, bound


class Reference:
    def __init__(self, d, bank, split):
        package = Path(os.environ['W']) / 'trajectory_v1/weighted-hands'
        self.old = RankedHands.load(package)
        self.rank_hash = digest(package / 'rank/best.npz')
        self.d = d
        self.bank = bank
        cat = bank.cat
        np.testing.assert_array_equal(self.old.base.catalog.decks, cat.decks)
        np.testing.assert_array_equal(self.old.base.catalog.frequency, cat.frequency)
        self.panel = Panel(
            Path(os.environ['B']) / 'analysis' / ('validation' if split == 1 else 'test'), d.c, cat
        )
        self.positions = np.full(len(d.c.points), -1, np.int32)
        self.positions[self.panel.frames] = np.arange(len(self.panel.frames))
        if self.panel.split != split or self.panel.info['limit'] != 64:
            raise ValueError('Wrong proposal panel')

    @tf.function(reduce_retracing=True)
    def weight(self, x):
        base = self.old.tables.forward(x)
        logits, _ = self.old.ranker((x, base))
        return tf.nn.softmax(logits)

    def batch(self, frames):
        d = self.d
        has = self.positions[frames] >= 0
        # Existing blind panel contains only nonempty hands. Empty hands are valid
        # observations for list prediction. Give them the same 64-list proposal rule.
        safe = np.where(has, self.positions[frames], self.panel.eligible[0])
        zero = self.panel.lengths[safe] == 0
        x = slice_panel(self.panel, np.where(zero, self.panel.eligible[0], safe))
        for i in np.flatnonzero(~has):
            f = frames[i]
            if d.c.points[f, 1] != 0:
                raise ValueError('Missing reference proposals')
            seen = d.p.public[f]
            ix, p, log, pool = self.bank.cat.candidates(
                int(d.p.size[f]), seen[seen > 0].tolist(), 64, np.random.default_rng(8021 + int(f))
            )
            size = len(ix)
            zero[i] = size == 0
            if size:
                x['valid'][i] = np.arange(64) < size
                x['index'][i, :size] = ix
                x['prior'][i, :size] = p
                x['log'][i, :size] = log
                x['pool'][i, :size] = pool
        x.update(z=d.p.context[frames], state=d.c.events[d.at[frames], :S].astype(np.int32))
        w = self.weight(tf.nest.map_structure(tf.constant, x)).numpy()
        n = len(frames)
        prob = np.empty((n, self.bank.space.width), np.float32)
        family = np.empty((n, len(self.bank.space.labels)), np.float32)
        for j in range(n):
            idx = x['valid'][j]
            prob[j], family[j] = self.bank.marginal(x['index'][j, idx], w[j, idx])
        # Mask all dummy rows. Exclude them from *every* paired comparison.
        prob[zero] = 0.0
        family[zero] = 0.0
        keep = x['index'][np.arange(n), w.argmax(1)]
        return (
            Distribution(bound(self.bank.space, prob, d.p.public[frames]), family),
            keep,
            ~zero,
            x,
            w,
        )
