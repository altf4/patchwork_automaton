"""Small random reads on the host, transferring only the selected minibatch."""

import numpy as np
import tensorflow as tf

from ..schema import S

HORIZON = 16


class Host:
    def __init__(self, inputs, arm):
        self.data = inputs
        self.arm = arm
        if arm == 'slots':
            from .memory import BoundaryIndex

            self.index = BoundaryIndex(inputs)

    def public(self, frames):
        d = self.data
        at = d.now[frames]
        public = {'state': d.c.events[at, :S].astype(np.int32)}
        if self.arm == 'attention':
            from .memory import numpy_window

            public.update(numpy_window(d.c.events, at, d.starts[frames]))
        if self.arm == 'slots':
            public.update(self.index.batch(d, frames))
        return public

    def batch(self, f):
        f = f.numpy()
        d = self.data
        c = d.c
        game = c.games_for_frame[f]
        rows = c.decks_dense[game]
        if hasattr(c, 'pools'):
            pool = c.pools[f]
            answers = c.answers[f, :, 0]
        else:
            pool, slots = c.pools_and_targets(f)
            answers = slots[:, :, 0]
        x = dict(
            z=d.public.context[f],
            ids=rows[:, :, 0].astype(np.int32),
            count=rows[:, :, 1].astype(np.float32),
            pool=pool.astype(np.float32),
            public=self.public(f),
        )
        y = dict(hand=answers.astype(np.int32), size=c.points[f, 1].astype(np.int32))
        if self.arm == 'tactical':
            j = d.now[f]
            last = c.eoffset[game] + c.games[game, 4] - 1
            loc = np.minimum(j[:, None] + np.arange(1, HORIZON + 1), last[:, None])
            ev = c.events[loc]
            y['future'] = d.role[ev[:, :, [S, S + 2]]].max((1, 2))
            y['complete'] = (j + HORIZON <= last).astype(np.float32)
        return tf.nest.map_structure(tf.constant, (x, y))
