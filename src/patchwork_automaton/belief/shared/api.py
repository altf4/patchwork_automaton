"""A reusable prediction and constrained world sampler for a single public prefix."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..deck_match import FirstGame
from ..recognition.api import Recognition, make_main, template
from ..recognition.conditioning import evidence, law
from ..recognition.posterior import MODES, labels_for, top_names
from ..recognition.public import bag, check_inventory, encode
from ..recognition.templates import best, propose, refine
from ..retrieval import subtract
from ..studies.forecast import Generator
from ..sampler import (
    Assignment,
    BeliefSampler,
    Position,
    UnsupportedPosition,
    check_position,
    feasible,
    ordered_library,
)
from ..schema import digest, read_json
from .calibrate import checked
from .predict import JointPredictor, Readout, single_inputs


class _Restricted:
    """Apply legal masks before shortlisting, including masks which compete for copies."""

    def __init__(self, bank, masks):
        self.bank = bank
        self.slot = bank.slot
        self.tags = bank.tags
        self.masks = masks

    def posterior(self, size, known, game, queue):
        ix, p = self.bank.posterior(size, known, game, queue)
        reserved = Counter(known)
        cards = sorted(set.union(*(set(m) for m in self.masks)))
        have = self.bank.cat.copies[np.ix_(cards, ix)].astype(np.int32)
        have -= np.array([reserved[c] for c in cards], np.int32)[:, None]
        keep = np.array([feasible(dict(zip(cards, row)), self.masks) for row in have.T], bool)
        if not keep.any():
            raise UnsupportedPosition('No compatible recorded main satisfies all effect masks')
        return ix[keep], p[keep] / p[keep].sum()


class _Allocator(BeliefSampler):
    """Reuse the inventory checks and conditional decoder on a prepared forecast."""

    def __init__(self, model, catalog, names):
        super().__init__(model, catalog, names)
        ids = tf.constant(catalog.decks[:, :, 0], tf.int32)
        self.generator = Generator(SimpleNamespace(m=model, ids=ids, keys=self.keys), self.cards)

    def ordinary(self, forecast, n, rng):
        """Compiled path for ordinary hands. It uses the benchmark's exact draw kernel."""
        index, p = forecast.deck._distribution
        h, lib = map(int, forecast.position.events[-1, [5, 7]])
        pools = subtract(self.catalog.decks[index], forecast.exposed)[None].astype(np.float32)
        sampled, selected = self.generator.draw(
            forecast.output.z,
            index[None].astype(np.int32),
            pools,
            p[None],
            np.zeros_like(pools),
            np.array([h], np.int32),
            rng.random((1, n, h + 1)),
            tf.constant(False),
        )
        worlds = []
        for row, j in zip(sampled.numpy()[0], selected.numpy()[0], strict=True):
            deck = template(forecast.deck._bank, j)
            hand = tuple(map(int, row))
            left = Counter(dict(deck.main))
            left.subtract(forecast.exposed)
            left.subtract(hand)
            if len(hand) != h or any(q < 0 for q in left.values()) or left.total() != lib:
                raise ValueError('Sample lost inventory')
            library = ordered_library(list(left.elements()), lib, {}, rng)
            worlds.append(Assignment(int(j), hand, library, {}, deck))
        return worlds

    def _prepare(self, position, k, rng, limit, memory, rank_lists, first_game):
        if memory is None or memory.position is not position or memory.allocator is not self:
            raise ValueError('Expected this position and its own prepared forecast')
        decks = memory.sample_decks(k, rng)
        unknown = [o for o in position.hidden if o.known is None]
        constrained = sorted(
            (o for o in unknown if o.allowed is not None), key=lambda o: len(o.allowed)
        )
        return (
            decks,
            memory.output.z,
            memory.output.history,
            memory.exposed,
            memory.reserve,
            constrained,
            unknown,
        )


@dataclass(frozen=True, repr=False)
class Forecast:
    """Reuse the public computation across repeated sets of stochastic worlds.

    The consensus and copy probabilities incorporate exact known identities.
    Non-singleton legal masks are applied to whole-list proposals and allocations.
    """

    deck: Recognition
    position: Position
    output: Readout
    allocator: _Allocator
    exposed: list
    reserve: list
    fallback: tuple | None = None

    @property
    def supported(self):
        return self.deck._distribution is not None

    def sample_decks(self, n, rng):
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('Supply a positive draw count')
        if self.supported or self.fallback is None:
            return self.deck.sample(n, rng)
        indices, weights, known, size = self.fallback
        anchors = rng.choice(indices, size=n, p=weights)
        cache = {
            j: refine(self.deck._bank, j, self.deck._prob, known, size) for j in np.unique(anchors)
        }
        return [cache[j] for j in anchors]

    def sample(self, n: int, rng: np.random.Generator) -> list[Assignment]:
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('Supply a positive draw count')
        pos = self.position
        if (
            self.supported
            and pos.events[-1, 5]
            and not (pos.hidden or pos.known_hand or pos.known_library)
        ):
            return self.allocator.ordinary(self, n, rng)
        return self.allocator.sample(pos, n, rng, memory=self)


class JointSampler:
    """Pass a redacted position. No true registration or game random state is accepted."""

    def __init__(self, names, engine, calibration):
        self.names = tuple(names)
        self.lookup = {n: i for i, n in enumerate(names)}
        self.engine = engine
        self.calibration = calibration
        self.allocator = _Allocator(engine.net, engine.bank.cat, self.names)

    @classmethod
    def load(cls, root):
        path = Path(root)
        vocab = read_json(path / 'vocab.json')
        if digest(path / 'traits.npy') != vocab['traits_sha256']:
            raise ValueError('Incompatible card traits')
        reader = JointPredictor.load(
            path / 'fit', path / 'lists', np.load(path / 'traits.npy'), digest(path / 'vocab.json')
        )
        return cls(vocab['names'], reader, checked(path / 'calibration.json', reader.signature))

    def infer(
        self,
        position: Position,
        *,
        game: int = 1,
        queue: str | None = None,
        first: FirstGame | None = None,
        mode: str | None = None,
        allow_repair: bool = False,
    ) -> Forecast:
        """Predict the current main once. Worlds condition on individual complete draws.

        By default, abstain from sampling when no training main is compatible.
        Optional repair keeps the public inventory and adapts a nearby template.
        Never relax a game-rule constraint to make a sample possible.
        """
        size, exposed, reserve = check_position(position, len(self.names))
        bank = self.engine.bank
        if size > bank.bound:
            raise UnsupportedPosition('Main exceeds training support')
        check_inventory(exposed, size, len(self.names))
        # Own a stable snapshot if a caller advances its observation buffer in place.
        position = replace(
            position,
            events=np.array(position.events, copy=True),
            board=np.array(position.board, copy=True),
            known_hand=tuple(position.known_hand),
            known_library=tuple(position.known_library),
            hidden=tuple(position.hidden),
        )
        clues = encode(
            position, len(self.names), size, exposed, game=game, queue=queue, first=first
        )
        if mode is None:
            mode = 'match' if first is not None or clues['extra'][0, 2] else 'public'
        if (
            mode not in MODES
            or (mode == 'public' and clues['extra'][0, 2])
            or (first is not None and mode != 'match')
        ):
            raise ValueError('Choose a mode consistent with the available observations')
        x = single_inputs(position, clues)
        # Private facts count once as inventory constraints. Never inject them into
        # the learned public feature channels or the recurrent state.
        known = list(reserve)
        masks = []
        for obj in position.hidden:
            if obj.known is None and obj.allowed is not None:
                if len(obj.allowed) == 1:
                    known.append(next(iter(obj.allowed)))
                else:
                    masks.append(obj.allowed)
        shown = bag(known, max(1, len(known)))[None]
        output = self.engine.read(x, shown)
        weights, corrections = self.calibration[mode]
        q = output.consensus(x, weights)
        main = make_main(
            known, top_names(bank.space, q.copies, np.array([size - len(known)]))[0], size
        )
        extra = x['extra'][0]
        anchor, available, repaired = best(bank, extra, shown[0], q.copies[0])
        if available != bool(output.compatible[0]):
            raise ValueError('Inconsistent catalogue support')
        distribution = closest = fallback = None
        if available:
            shortlist = _Restricted(bank, masks) if masks else bank
            proposal = evidence(shortlist, extra, shown[0], output.neural, output.prior, 0)
            distribution = law(proposal, corrections[labels_for(x)[0]])
            if masks:
                anchor = distribution[0][np.argmax(distribution[1])]
            closest = template(bank, anchor)
        elif allow_repair:
            if masks:
                raise UnsupportedPosition('Cannot repair a list under ambiguous effect masks')
            indices, p, _ = propose(bank, size, known, int(extra[1]), int(extra[2]))
            fallback = (indices, p, known, size)
        order = np.argsort(-q.family[0], kind='stable')
        families = tuple((bank.space.labels[j], float(q.family[0, j])) for j in order)
        deck = Recognition(
            main, closest, repaired, families, Counter(known), q.copies[0], bank, distribution
        )
        return Forecast(deck, position, output, self.allocator, exposed, reserve, fallback)

    def sample(self, position, n, rng, **options):
        forecast = self.infer(position, **options)
        return forecast.deck, forecast.sample(n, rng)
