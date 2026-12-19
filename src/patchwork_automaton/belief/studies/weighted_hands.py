"""Public-only rollout worlds with an optional action-likelihood update.

Supply the current public Position and earlier main-one or end-step observations
from the same game. Each earlier observation carries its own board and a prefix
of the current public event sequence. No private deck, actual hand, training
corpus or legal-action menu is used during inference.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..sampler import Assignment, PublicMemory, UnsupportedPosition, check_position
from ..schema import MAX_OBJECTS, MAX_SLOTS, S, digest, read_json
from .core import named_roles, load_weights, traits
from .filter_eval import DEPTH
from .opponent import Behavior
from .particle import Likelihood, trajectories
from .ranked_hands import RankedHands
from .transitions import ACT, DRAW, observable_links, chains


@dataclass(frozen=True)
class Ensemble:
    """One probability per complete world. An expectation keeps their correlations."""

    worlds: tuple[Assignment, ...]
    weights: np.ndarray
    updates: int
    draws: int

    def __post_init__(self):
        w = np.array(self.weights, dtype=float, copy=True)
        if (
            w.shape != (len(self.worlds),)
            or not len(w)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not np.isclose(w.sum(), 1, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError('Need a normalized probability for each world')
        w.setflags(write=False)
        object.__setattr__(self, 'weights', w)

    @property
    def effective_size(self):
        return 1.0 / float(self.weights @ self.weights)

    def expectation(self, values):
        """Average one value or a vector per world, keeping world order fixed."""
        v = np.asarray(values, dtype=float)
        if not v.ndim or len(v) != len(self.worlds) or not np.isfinite(v).all():
            raise ValueError('Supply a finite value or array per sampled world')
        return np.tensordot(self.weights, v, axes=1)

    def probability_held(self, names, at_least=1):
        """Chance of at least that many copies across a set of vocabulary indices."""
        if not isinstance(at_least, (int, np.integer)) or at_least < 1:
            raise ValueError('Positive integer copy threshold required')
        ids = frozenset(names)
        if not ids or any(not isinstance(x, (int, np.integer)) or x < 4 for x in ids):
            raise ValueError('Supply one or more card name indices')
        return float(
            self.expectation(
                [sum(card in ids for card in world.hand) >= at_least for world in self.worlds]
            )
        )


def public_chain(positions, vocab_size):
    """Use the same public inventory rule and transition detector as the study."""
    if not positions:
        raise ValueError('A current position is required')
    n = len(positions)
    now = np.asarray([len(p.events) - 1 for p in positions], np.int32)
    if np.any(np.diff(now) <= 0):
        raise UnsupportedPosition('Expected earlier public observations in time order')
    events = np.asarray(positions[-1].events)
    sizes = np.empty(n, np.int32)
    shown = np.zeros((n, MAX_OBJECTS), np.int16)
    for i, p in enumerate(positions):
        size, known, _ = check_position(p, vocab_size)
        if p.known_hand or p.known_library or p.hidden:
            raise UnsupportedPosition('Need public ordinary positions without private constraints')
        if not np.array_equal(events[: now[i] + 1], p.events):
            raise UnsupportedPosition('Earlier positions must share the same event prefix')
        sizes[i] = size
        shown[i, : len(known)] = sorted(known, reverse=True)
    # Use signed counts because both hand and library lengths can decrease.
    raw = events.astype(np.int32, copy=False)
    links = observable_links(raw, now, np.zeros(n, np.int32), shown, sizes)
    return raw, now, links


class WeightedHands:
    """Combine the fixed ranking model with the validation-tempered opponent likelihood."""

    def __init__(self, ranked, behavior, strength):
        if not 0 <= strength <= 1:
            raise ValueError('Invalid evidence strength')
        self.ranked = ranked
        self.names = ranked.names
        self.strength = float(strength)
        # The standalone interface needs only the neural likelihood. The study's
        # separate empirical control does not participate in the weight update.
        self.likelihood = Likelihood(behavior, None, None)

    @classmethod
    def load(cls, root):
        root = Path(root)
        ranked = RankedHands.load(root)
        folder = root / 'opponent'
        inputs = read_json(root / 'rank/best.json')['inputs']
        choice = read_json(folder / 'selection.json')
        provenance = read_json(folder / 'receipt.json')
        if (
            choice['inputs'] != inputs
            or provenance['inputs'] != inputs
            or provenance['opponent'] != digest(folder / 'best.npz')
            or provenance['rank'] != digest(root / 'rank/best.npz')
            or choice['chosen']['raw'] != provenance['strength']
            or ranked.hand_scale != provenance['scale']
        ):
            raise ValueError('Different opponent, ranker, validation settings or corpus')
        c = SimpleNamespace(
            names=ranked.names,
            vocab=read_json(root / 'vocab.json'),
            traits=np.load(root / 'traits.npy'),
        )
        d = SimpleNamespace(
            c=c,
            cards=ranked.base.cards,
            role=named_roles(c),
            cost=np.rint(6 * traits(c, 'mana_value_scaled')).astype(np.int32),
        )
        model = Behavior(d)
        model(
            dict(
                hand=tf.ones([1, MAX_SLOTS], tf.int32),
                z=tf.zeros([1, 192]),
                state=tf.ones([1, S], tf.int32),
            )
        )
        load_weights(folder, model, inputs, 'opponent')
        return cls(ranked, model, choice['chosen']['raw'])

    def memory(self):
        """Keep one such GRU memory per game and observer."""
        return PublicMemory(self.ranked.base)

    def _contexts(self, positions, events, now, memory):
        boards = [np.asarray(p.board, dtype=np.int32) for p in positions]
        owner = np.repeat(np.arange(len(boards), dtype=np.int32), [len(b) for b in boards])
        obs = np.concatenate(boards)
        hidden = tf.gather(memory.states[0], now)
        base = self.ranked.base
        return base.model.position(
            base.cards, tf.constant(events[now, :S]), tf.constant(obs), tf.constant(owner), hidden
        ).numpy()

    def _update(self, positions, chain, worlds, memory, rng):
        events, now, links = chain
        end = np.asarray([len(now) - 1], np.int32)
        observed = links[0][chains(end, links[0], depth=DEPTH)]
        actions = int((observed == ACT).sum())
        draws = int((observed == DRAW).sum())
        k = len(worlds)
        if not actions or not self.strength:
            return Ensemble(worlds, np.full(k, 1 / k), 0, draws)
        z = self._contexts(positions, events, now, memory)
        state = events[now, :S]
        hand = np.zeros((1, k, MAX_SLOTS), np.int32)
        hand[0, :, : int(state[-1, 5])] = np.asarray([w.hand for w in worlds], np.int32)

        def likelihood(start, ids, shown):
            controls = np.zeros(ids.shape, np.float32)
            return self.likelihood.log_likelihood(
                ids, z[start], state[start], shown, controls
            ).numpy()

        public = SimpleNamespace(c=SimpleNamespace(events=events), now=now)
        trace, _, _ = trajectories(public, links, end, hand, likelihood, rng, depth=DEPTH)
        scores = self.strength * trace[0, :, :, 0].sum(0, dtype=float)
        mass = np.exp(scores - scores.max())
        return Ensemble(worlds, mass / mass.sum(), actions, draws)

    def infer(self, position, k, rng, *, earlier=(), mode='scaled', limit=64, memory=None):
        """Infer, then keep all sampled worlds and their normalized weights.

        Earlier observations are chronological, exclude the current query, and
        share its full public prefix. The most recent 12 intervals are used.
        A missing or ambiguous transition breaks the chain. Earlier positions
        without useful evidence give equal weights. Use memory() to cache the GRU.
        """
        positions = (*tuple(earlier)[-DEPTH:], position)
        chain = public_chain(positions, len(self.names))
        if memory is None:
            memory = self.memory()
        _, worlds = self.ranked.infer(position, k, rng, mode=mode, limit=limit, memory=memory)
        return self._update(positions, chain, tuple(worlds), memory, rng)
