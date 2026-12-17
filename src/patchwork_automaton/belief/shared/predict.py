"""Batch and single-position inference using only inputs available to the observer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..data import expand
from ..recognition.bank import Bank
from ..recognition.posterior import Distribution, Predictor, coherent, labels_for, mix, setting
from ..recognition.public import BOARD, OUR, PAST, WINDOW
from ..schema import E, digest
from .model import load, public_inputs


def frame_inputs(d, frames, mode='match'):
    """Read clipped event prefixes and public objects, never old contexts or answers."""
    c = d.c
    frames = np.asarray(frames, dtype=np.int32)
    length = c.points[frames, 0].astype(np.int32) + 1
    at = np.stack([np.arange(len(frames), dtype=np.int32), length - 1], axis=1)
    step = np.minimum(np.arange(length.max())[None, :], length[:, None] - 1)
    events = c.events[c.eoffset[d.game[frames], None] + step]
    owner, col = expand(c.points[frames, 2])
    board = c.objects[c.ooffset[frames][owner] + col]
    batch = dict(events=events.astype(np.int32), at=at, owner=owner, objects=board.astype(np.int32))
    return public_inputs(batch, setting(d.inputs(frames), mode))


def single_inputs(position, clues):
    events = np.asarray(position.events, dtype=np.int32)
    board = np.asarray(position.board, dtype=np.int32)
    batch = dict(
        events=events[None],
        at=np.array([[0, len(events) - 1]], np.int32),
        owner=np.zeros(len(board), np.int32),
        objects=board,
    )
    return public_inputs(batch, clues)


SIGNATURE = {
    k: tf.TensorSpec([None, *s], tf.int32)
    for k, s in dict(
        events=[None, E],
        at=[2],
        owner=[],
        objects=[5],
        seen=[BOARD],
        ours=[OUR],
        first=[PAST],
        friends=[PAST],
        seq=[WINDOW, 3],
        extra=[3],
    ).items()
}


@dataclass
class Readout:
    neural: Distribution
    prior: Distribution
    z: tf.Tensor
    history: tf.Tensor

    @property
    def compatible(self):
        return self.prior.family.sum(1) > 0

    def consensus(self, x, weights):
        w = np.asarray(weights, np.float32)[labels_for(x)]
        w[~self.compatible] = 1.0
        return mix(self.prior, self.neural, w)


class JointPredictor(Predictor):
    """An empirical catalogue and a single trainable model."""

    @classmethod
    def load(cls, network, bank, traits, vocab):
        space, net, meta = load(network, traits, vocab)
        inputs = dict(
            data=meta['inputs'], vocab=vocab, space=meta['space'], era=meta['options']['era']
        )
        catalogue = dict(inputs, data=meta['options'].get('catalogue_data', meta['inputs']))
        result = cls(space, net, meta, Bank.load(bank, space, catalogue))
        result.signature = dict(
            network=meta['weights'], bank=digest(Path(bank) / 'bank.json'), **inputs
        )
        return result

    @tf.function(input_signature=[SIGNATURE])
    def forward(self, x):
        (logits, cls), z, hist, _ = self.net(x, training=False)
        return tf.sigmoid(logits), tf.nn.softmax(cls), z, hist

    def read(self, x, shown):
        raw, cls, z, hist = self.forward(x)
        q = coherent(self.space, raw.numpy(), shown, x['extra'][:, 0])
        return Readout(Distribution(q, cls.numpy()), self.catalogue(x, shown), z, hist)

    def neural(self, x, shown):
        return self.read(x, shown).neural
