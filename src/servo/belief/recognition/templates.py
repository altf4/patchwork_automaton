"""A coherent candidate main deck and a limited number of substitutions."""

from collections import Counter
import numpy as np

from ..deck_sampling import DeckList


def quantiles(index, p, limit, offset=0.5):
    """A bounded, stratified shortlist. Preserve the full distribution when feasible."""
    if not len(p) or limit < 1 or not 0 <= offset < 1:
        raise ValueError('Invalid shortlist')
    if len(index) <= limit:
        return index, p
    cdf = p.cumsum(dtype=float)
    positions = (np.arange(limit) + offset) / limit
    i, n = np.unique(np.searchsorted(cdf, cdf[-1] * positions, side='right'), return_counts=True)
    return index[i], n.astype(float) / limit


def propose(bank, size, known, game, queue, *, limit=256, offset=0.5):
    """Draw proposals before considering any current hidden answer."""
    index, prior = bank.posterior(size, known, game, queue)
    valid = bool(len(index))
    if not valid:
        from ..retrieval import softmax

        index = bank.nearest(size, known)
        prior = softmax(bank.priors[int(game > 1), int(queue)][index])
    index, weight = quantiles(index, prior, limit, offset)
    return index, weight, valid


def similarity(bank, index, prob, known):
    """Score agreement on all copy thresholds. Known copies have unit probability."""
    all_prob = np.append(prob, np.float32(0.0))
    if len(known):
        required = bank.space.index(np.sort(np.asarray(known, dtype=np.int32))[None])[0]
        all_prob[required[required >= 0]] = 1.0
    indices = bank.slot[index, : int(bank.cat.size[index].max())]
    return all_prob[indices].sum(1, dtype=float) - 0.5 * bank.cat.size[index]


def refine(bank, template, prob, known, size, edits=4):
    """Force confirmed facts, correct size, then replace up to four weaker copies.

    This is a point estimate. A high-probability threshold is preferred, subject
    to the empirical cap for each name and the lower bound of exposed copies.
    """
    if edits < 0:
        raise ValueError('Negative edit budget')
    physical = bank.slot[template]
    physical = physical[physical >= 0]
    required = Counter(known)
    if len(known) > size:
        raise ValueError('Inconsistent exposed count')
    if len(known):
        must = bank.space.index(np.sort(np.asarray(known, dtype=np.int32))[None])[0]
        physical = physical[~np.isin(physical, must)]
    n = size - len(known)
    desired = np.argsort(-prob[physical], kind='stable')
    kept = physical[desired[:n]]
    # Add missing unseen copies before permitting discretionary substitutions.
    budget = max(0, n - len(kept)) + edits
    if budget and len(kept):
        values = prob.copy()
        values[kept] = 0
        k = min(budget, len(values))
        possible = np.argpartition(-values, k - 1)[:k]
        possible = possible[values[possible] > 0]
        candidates = np.concatenate([kept, possible])
        kept = candidates[np.argsort(-prob[candidates], kind='stable')[:n]]
    elif n and not len(kept):
        kept = np.argsort(-prob, kind='stable')[:n]
    if len(kept) != n:
        raise ValueError('Unable to fill main')
    total = required.copy()
    total.update(bank.space.name[kept].tolist())
    if any(q > max(int(bank.space.caps[i]), required[i]) for i, q in total.items()):
        raise ValueError('Copy bound exceeded')
    return DeckList(tuple(sorted((int(i), int(q)) for i, q in total.items())))


def best(bank, features, shown, prob):
    size, game, q = map(int, features)
    known = shown[shown > 0].tolist()
    indices, p, valid = propose(bank, size, known, game, q)
    score = similarity(bank, indices, prob, known)
    ix = int(indices[np.argmax(score + 1e-7 * p)])
    return ix, valid, refine(bank, ix, prob, known, size)
