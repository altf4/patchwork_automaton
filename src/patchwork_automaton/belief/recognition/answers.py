"""Evaluation only. No registered card, label or future frame enters a forecast."""

import numpy as np

from ..data import expand
from ..schema import S
from .posterior import top_names
from .space import unpack


def histogram(ids, width):
    r, j = np.nonzero(ids)
    bins = r * width + ids[r, j]
    return np.bincount(bins, minlength=len(ids) * width).reshape(len(ids), width).astype(np.int16)


def exposed_names(d, f):
    """Names observed on the opponent's board or via a public target-side channel."""
    n = len(f)
    c = d.c
    width = len(c.names)
    mask = np.zeros((n, width), bool)
    r, k = expand(c.points[f, 0].astype(np.int32) + 1)
    at = c.eoffset[d.game[f]][r] + k
    channel = c.events[at[:, None], S + np.array([0, 2, 4, 6, 8])]
    mask[r[:, None], channel] = True
    # Include every A-owned object at the supported boundaries through this one.
    first = c.foffset[d.game[f]]
    row, local = expand(f - first + 1)
    shown = d.p.public[first[row] + local]
    i, j = np.nonzero(shown)
    mask[row[i], shown[i, j]] = True
    mask[:, 0] = False
    return mask


def hits(values, labels):
    row = np.arange(len(labels))
    return np.sum(
        np.where(labels >= 0, values[row[:, None], np.maximum(0, labels)], 0.0), 1, dtype=float
    )


def quadratic(baseline, model, target, count):
    """Linear and quadratic terms in the Brier change over the mixture weight."""
    diff = model - baseline
    lin = 2 * (np.einsum('ij,ij->i', diff, baseline, dtype=float) - hits(diff, target))
    quad = np.einsum('ij,ij->i', diff, diff, dtype=float)
    return np.stack([lin / count, quad / count], 1)


def matching(forecast, target):
    return np.minimum(forecast, target).sum(axis=1)


class Answers:
    def __init__(self, d, frames, space, training_family, *, history=True):
        self.space = space
        self.vocab = len(d.c.names)
        self.n = len(frames)
        self.game = d.game[frames]
        self.family = training_family[self.game]
        self.shown = d.p.public[frames]
        self.known = histogram(self.shown, self.vocab)
        self.open = (self.shown > 0).sum(1)
        self.size = d.p.size[frames].astype(np.int32)
        self.count = self.size - self.open
        deck = d.c.decks_dense[self.game]
        true = unpack(deck)
        self.tokens = space.index(true)
        self.actual = histogram(true, self.vocab)
        self.residual = self.actual - self.known
        if (
            np.any(self.residual < 0)
            or np.any(self.count <= 0)
            or not np.array_equal(self.residual.sum(1), self.count)
        ):
            raise ValueError('Unsupported private inventory')
        if history:
            self.never = ~exposed_names(d, frames)
            self.hidden = self.actual * self.never
            self.nhidden = self.hidden.sum(1)
            self.hidden_names = (self.hidden > 0).sum(1)

    def mixture(self, base, net):
        card = quadratic(base.copies, net.copies, self.tokens, self.count)
        family = quadratic(base.family, net.family, self.family[:, None], 1.0)
        return np.stack([card, family], axis=1)

    def score_counts(self, estimate):
        """A single predicted main may conserve public facts while differing from every template."""
        credit = matching(estimate, self.residual)
        value = credit / self.count
        no_seen = (np.minimum(estimate, self.hidden)).sum(1)
        correct = ((estimate > 0) & (self.hidden > 0)).sum(1)
        proposed = ((estimate > 0) & self.never).sum(1)
        return dict(
            recovered=value,
            missed=(self.count - credit).astype(float),
            exact=(credit == self.count).astype(float),
            within_three=(self.count - credit <= 3).astype(float),
            ninety=(value >= 0.90).astype(float),
            novel_recall=np.divide(
                no_seen, self.nhidden, out=np.full(self.n, np.nan), where=self.nhidden > 0
            ),
            novel_f1=np.divide(
                2 * correct,
                self.hidden_names + proposed,
                out=np.full(self.n, np.nan),
                where=self.hidden_names > 0,
            ),
        )

    def evaluate(self, estimate, *, include_point=True):
        q, p = estimate.copies, estimate.family
        if not np.all(np.isfinite(q)) or q.min() < -1e-5 or q.max() > 1.00001:
            raise ValueError('Invalid copy probabilities')
        source_hit = hits(q, self.tokens)
        brier = 1 + (np.einsum('ij,ij->i', q, q, dtype=float) - 2 * source_hit) / self.count
        rows = dict(count_score=brier)
        if self.space.labels != ['<disabled>']:
            family_brier = 1 + (p.astype(float) ** 2).sum(1) - 2 * hits(p, self.family[:, None])
            ix = np.argmax(p, axis=1)
            k = min(p.shape[1], 3)
            rows.update(
                family_score=family_brier,
                family_hit=(ix == self.family).astype(float),
                family_top3=(np.argpartition(-p, k - 1, axis=1)[:, :k] == self.family[:, None])
                .any(1)
                .astype(float),
                confidence=p.max(1),
            )
        if include_point:
            point = top_names(self.space, q, self.count)
            estimate = histogram(point, self.vocab)
            rows.update(self.score_counts(estimate))
        return rows
