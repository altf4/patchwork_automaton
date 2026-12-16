"""Opt-in joint hand and ranked list sampler for public, ordinary-hand positions.

Import this module with the extracted weighted-hands/src on PYTHONPATH.
The separate research checkpoint supplies the new public encoder and decoder.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.deck_sampling import DeckList
from patchwork_automaton.belief.sampler import (
    Assignment,
    BeliefSampler,
    PublicMemory,
    ordered_library,
)
from patchwork_automaton.belief.schema import read_json
from patchwork_automaton.belief.studies.core import load_weights, named_roles, traits
from patchwork_automaton.belief.studies.filter_eval import DEPTH
from patchwork_automaton.belief.studies.forecast import Generator
from patchwork_automaton.belief.studies.host import Host
from patchwork_automaton.belief.studies.joint_eval import JointForecast, build
from patchwork_automaton.belief.studies.rank import Shared
from patchwork_automaton.belief.studies.weighted_hands import (
    Ensemble,
    WeightedHands,
    public_chain,
)


@dataclass
class Contexts:
    deck: PublicMemory
    hand: PublicMemory

    def update(self, events):
        self.deck.update(events)
        self.hand.update(events)


def windows(events):
    """Construct both causal windows from a single game prefix."""
    first = np.zeros(1, dtype=np.int32)
    data = SimpleNamespace(
        now=np.array([len(events) - 1], np.int32),
        starts=first,
        c=SimpleNamespace(events=events, eoffset=first, games_for_frame=first),
    )
    parts = {k: Host(data, k).public(first) for k in ('attention', 'slots')}
    return tf.nest.map_structure(tf.constant, parts)


class JointHands(JointForecast):
    """Use the two selected public encoders, the new ranker and the fresh hand head."""

    def __init__(self, bundle, joint):
        bundle = Path(bundle)
        self.opponent = WeightedHands.load(bundle)
        ranked = self.opponent.ranked
        self.names = ranked.names
        self.initial, self.rank = ranked.tables, ranked.ranker
        self.catalog = ranked.base.catalog
        inputs = read_json(bundle / 'rank/best.json')['inputs']
        c = SimpleNamespace(
            names=self.names,
            vocab=read_json(bundle / 'vocab.json'),
            traits=np.load(bundle / 'traits.npy'),
        )
        keys = ('land', 'creature', 'instant', 'sorcery')
        kind = np.select(
            [traits(c, 'type.' + name) > 0 for name in keys], [1, 2, 3, 4], default=5
        ).astype(np.int32)
        kind[:4] = 0
        d = SimpleNamespace(
            c=c,
            model=ranked.base.model,
            cards=ranked.base.cards,
            role=named_roles(c),
            kind=kind,
            cost=np.rint(6 * traits(c, 'mana_value_scaled')).astype(np.int32),
        )
        self.net = build(d)
        self.selected = load_weights(Path(joint), self.net, inputs, 'joint')
        self.fresh = BeliefSampler(self.net.base, self.catalog, self.names)
        self.cards = self.fresh.cards
        self.shared = Shared(self.fresh)
        self.qty = tf.constant(self.catalog.decks[:, :, 1], tf.float32)
        self.generate = Generator(self.shared, self.cards)

    def memory(self):
        return Contexts(self.opponent.memory(), PublicMemory(self.fresh))

    @tf.function(reduce_retracing=True)
    def _proposal(self, x, more):
        _, models, _ = self.forward(x, more)
        return models['joint_rank']

    def _prepare(self, position, rng, limit, memory):
        x, exposed = self.opponent.ranked._context(position, rng, limit, memory.deck)
        fresh_z = self.fresh.context(position, memory.hand)[0]
        both = dict(x, original_z=x['z'], z=fresh_z)
        weights, delta = self._proposal(both, windows(position.events))
        return both, exposed, weights, delta

    def infer(self, position, k, rng, *, earlier=(), memory=None, limit=64, update=True):
        """Draw k worlds. The optional update retains every world and adjusts its weight."""
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError('Supply a positive integer number of worlds')
        positions = (*tuple(earlier)[-DEPTH:], position)
        chain = public_chain(positions, len(self.names))
        if memory is None:
            memory = self.memory()
        x, exposed, weights, delta = self._prepare(position, rng, limit, memory)
        h, n = map(int, position.events[-1, [5, 7]])
        hands, lists = self.generate.draw(
            x['z'],
            x['index'],
            x['pool'],
            weights,
            delta,
            x['state'][:, 5],
            rng.random((1, k, h + 1)),
            tf.constant(False),
        )
        worlds = []
        for cards, deck in zip(hands.numpy()[0], lists.numpy()[0], strict=True):
            pairs = tuple((int(i), int(q)) for i, q in self.catalog.decks[deck] if q)
            inventory = Counter(dict(pairs))
            hand = tuple(map(int, cards))
            inventory.subtract([*exposed, *hand])
            if len(hand) != h or inventory.total() != n or any(q < 0 for q in inventory.values()):
                raise ValueError('Inconsistent sampled inventory')
            library = ordered_library(list(inventory.elements()), n, {}, rng)
            main = DeckList(pairs, list_id=int(deck))
            worlds.append(Assignment(int(deck), hand, library, {}, main))
        if not update:
            return Ensemble(tuple(worlds), np.full(k, 1 / k), 0, 0)
        return self.opponent._update(positions, chain, tuple(worlds), memory.deck, rng)
