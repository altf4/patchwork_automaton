"""Sample legal hidden card assignments. This API never accepts a live game or deal seed."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from .deck_network import load_deck_net
from .deck_posterior import factors, first_probabilities, public_bins
from .deck_sampling import DeckGenerator, DeckList, pairs, representative
from .network import MEMORY, D, load_model
from .retrieval import Catalog, softmax
from .schema import (
    EXILE,
    FACE,
    HAND,
    MAX_EVENTS,
    MAX_OBJECTS,
    MAX_SLOTS,
    E,
    S,
    digest,
    read_json,
)


class UnsupportedPosition(ValueError):
    """No supported completion. The playing policy should keep its original move."""


@dataclass(frozen=True)
class HiddenObject:
    """A distinguishable hidden card. Keys refer to public objects, never model features."""

    key: str
    zone: int
    origin: int
    known: int | None = None
    allowed: frozenset[int] | None = None


@dataclass(frozen=True)
class Position:
    """A is the opponent. Rows use the public schema documented in schema.py.

    Zero-based library offsets count from the top. The public board uses
    placeholder 2 even for hidden objects the observer has privately seen.
    Provide every such A-owned object separately in hidden, exactly once.
    """

    events: np.ndarray
    board: np.ndarray
    hidden: tuple[HiddenObject, ...] = ()
    known_hand: tuple[int, ...] = ()
    known_library: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Assignment:
    list_id: int | None
    hand: tuple[int, ...]
    library: tuple[int, ...]
    objects: dict[str, int]
    deck: DeckList | None = None


def ordered_library(unordered, n, known, rng):
    """Fill only unconstrained positions with a uniform permutation."""
    if any(not 0 <= i < n for i in known) or len(unordered) + len(known) != n:
        raise UnsupportedPosition('Inconsistent library constraints')
    rest = iter(rng.permutation(unordered).tolist())
    return tuple(int(known[i] if i in known else next(rest)) for i in range(n))


def feasible(inventory, masks):
    """Find an augmenting path per slot, treating identical copies separately."""
    if not masks:
        return True
    edges = [
        [
            (card, i)
            for card, n in inventory.items()
            if card in mask
            for i in range(min(n, len(masks)))
        ]
        for mask in masks
    ]
    edges.sort(key=len)
    owner = {}

    def match(slot, seen):
        for copy in edges[slot]:
            if copy in seen:
                continue
            seen.add(copy)
            if copy not in owner or match(owner[copy], seen):
                owner[copy] = slot
                return True
        return False

    return all(match(slot, set()) for slot in range(len(edges)))


def check_position(position, ncards):
    events, board = np.asarray(position.events), np.asarray(position.board)
    if events.ndim != 2 or events.shape[1] != E or not 1 <= len(events) <= MAX_EVENTS:
        raise UnsupportedPosition('Expected a continuous public history of 1 to 512 events')
    if board.ndim != 2 or board.shape[1] != 5 or len(board) > MAX_OBJECTS:
        raise UnsupportedPosition('Bad public object matrix')
    if not np.issubdtype(events.dtype, np.integer) or not np.issubdtype(board.dtype, np.integer):
        raise UnsupportedPosition('Only integer public observations are supported')
    if (events[:, S:] < 0).any() or (events[:, S:] >= ncards).any():
        raise UnsupportedPosition('Unknown event card ID')
    if (events[:, 5:9] < 0).any() or (events[:, 5:9] > 1000).any():
        raise UnsupportedPosition('Invalid hand or library size')
    if ((board[:, 1] < 1) | (board[:, 1] > 10)).any() or (
        (board[:, 0] < 1) | (board[:, 0] >= ncards)
    ).any():
        raise UnsupportedPosition('Unknown public card or role')
    if events[-1, 1] not in (3, 11):
        raise UnsupportedPosition('First version scores main-one and end-step boundaries')
    hand, library = int(events[-1, 5]), int(events[-1, 7])
    owners = np.isin(board[:, 1], [1, 3, 5, 8])
    num = Counter()
    exposed = []
    for c, role, _, _, _ in board[owners]:
        if c == 2 and role in (1, 8, 5):
            num[EXILE if role == 5 else FACE] += 1
        elif c >= 4:
            exposed.append(int(c))
        else:
            raise UnsupportedPosition('Unresolved card on the public board')
    if num != Counter(obj.zone for obj in position.hidden):
        raise UnsupportedPosition('Each hidden permanent and exile card needs an explicit slot')
    if len({o.key for o in position.hidden}) != len(position.hidden):
        raise UnsupportedPosition('Duplicate public object key')
    fixed = dict(position.known_library)
    if len(fixed) != len(position.known_library) or any(not 0 <= i < library for i in fixed):
        raise UnsupportedPosition('Conflicting or invalid known library position')
    if len(position.known_hand) > hand or hand + len(position.hidden) > MAX_SLOTS:
        raise UnsupportedPosition('Unsupported hand or slot count')
    for obj in position.hidden:
        if obj.zone not in (FACE, EXILE) or not 0 <= obj.origin < len(events):
            raise UnsupportedPosition('Invalid zone or origin')
        if obj.allowed is not None and (
            not obj.allowed or any(not 4 <= c < ncards for c in obj.allowed)
        ):
            raise UnsupportedPosition('Invalid legal card set')
        if obj.known is not None and obj.allowed is not None and obj.known not in obj.allowed:
            raise UnsupportedPosition('Known object violates its casting method')
    size = len(exposed) + hand + library + len(position.hidden)
    reserve = (
        exposed
        + list(position.known_hand)
        + list(fixed.values())
        + [o.known for o in position.hidden if o.known is not None]
    )
    if any(not 4 <= c < ncards for c in reserve):
        raise UnsupportedPosition('Invalid known identity')
    return size, exposed, reserve


class PublicMemory:
    """Optional per-observer GRU state. Reuse requires an identical event prefix."""

    def __init__(self, sampler):
        self.sampler = sampler
        self.events = np.empty((0, E), np.int32)
        self.states = self.final = None

    def update(self, events):
        if not self.sampler.model.recurrent:
            return None
        n = len(self.events)
        if n and not np.array_equal(self.events, events[:n]):
            n = 0
        if len(events) != n:
            seq, final = self.sampler.model.advance(
                self.sampler.cards, tf.constant(events[None, n:]), self.final if n else None
            )
            self.states = tf.concat((self.states, seq), axis=1) if n else seq
            self.final = final
            self.events = events.copy()
        return self.states


class BeliefSampler:
    """Reusable model and catalogue. All stochastic choices use the supplied planner RNG."""

    def __init__(self, model, catalog, names, generator=None, calibration=None, match_model=None):
        self.model, self.catalog, self.names = model, catalog, names
        self.generator = generator
        self.match_model = match_model
        self.calibration = calibration
        if calibration is not None:
            self.coefficients = np.asarray(calibration['coefficients'], float)
            self.fractions = np.asarray(calibration['fractions'], float)
            if (
                generator is None
                or self.coefficients.shape != (5, 3)
                or self.fractions.shape != (5,)
                or not np.isfinite(self.coefficients).all()
                or not ((self.fractions >= 0) & (self.fractions <= 1)).all()
            ):
                raise ValueError('Invalid deck calibration')
        self.lookup = {name: i for i, name in enumerate(names)}
        self.cards = model.cards()
        self.keys = model.list_embeddings(
            self.cards,
            tf.constant(catalog.decks[:, :, 0], tf.int32),
            tf.constant(catalog.decks[:, :, 1], tf.float32),
        )

    @classmethod
    def load(
        cls,
        pack,
        checkpoint,
        catalog,
        *,
        deck_checkpoint=None,
        calibration=None,
        match_checkpoint=None,
    ):
        pack = Path(pack)
        vocab = read_json(pack / 'vocab.json')
        fingerprint = digest(pack / 'vocab.json')
        if digest(pack / 'traits.npy') != vocab['traits_sha256']:
            raise ValueError('Bad trait table')
        traits = np.load(pack / 'traits.npy')
        model = load_model(checkpoint, traits, fingerprint)
        generator = None
        if deck_checkpoint is not None:
            generator = DeckGenerator(
                load_deck_net(deck_checkpoint, traits, fingerprint, digest(checkpoint))
            )
        weights = None
        if calibration is not None:
            weights = read_json(calibration)
            if (
                deck_checkpoint is None
                or weights['split'] != 1
                or weights['checkpoint'] != digest(deck_checkpoint)
                or weights['catalog'] != digest(catalog)
            ):
                raise ValueError('Incompatible deck calibration')
        match = None
        if match_checkpoint is not None:
            from .deck_partition import MatchModel

            if generator is None:
                raise ValueError('The match checkpoint needs a deck generator')
            match = MatchModel.load(match_checkpoint, traits, fingerprint, generator)
        return cls(
            model, Catalog.load(catalog, fingerprint), vocab['names'], generator, weights, match
        )

    def context(self, position, memory=None):
        history = np.asarray(position.events, dtype=np.int32)
        events = tf.convert_to_tensor(history[None])
        objects = tf.convert_to_tensor(np.asarray(position.board, dtype=np.int32))
        if memory is not None:
            if memory.sampler is not self:
                raise ValueError('Memory belongs to a different model')
            states = memory.update(history)
        else:
            states, _ = self.model.advance(self.cards, events)
        h = states[:, -1, :] if self.model.recurrent else None
        z = self.model.position(
            self.cards, events[:, -1, :S], objects, tf.zeros([len(position.board)], tf.int32), h
        )
        q = tf.math.l2_normalize(self.model.list_query(z), axis=1, epsilon=1.0e-6)
        return z, q, states

    def _retrieve(self, size, reserve, constrained, k, rng, limit, z, q, rank_lists):
        cat = self.catalog
        ix, prior, count_prior, remaining = cat.candidates(
            size, reserve, 0 if constrained else limit, rng
        )
        if not len(ix):
            raise UnsupportedPosition('No observed list consistent with public and private facts')
        if constrained:
            masks = [o.allowed for o in constrained]
            ok = np.array(
                [
                    feasible(Counter(dict(zip(cat.decks[d, :, 0], r))), masks)
                    for d, r in zip(ix, remaining)
                ]
            )
            if not ok.any():
                raise UnsupportedPosition('Cannot satisfy required hidden card types')
            ix, prior, remaining = ix[ok], prior[ok], remaining[ok]
            count_prior = count_prior[ok]
        weights = count_prior
        if rank_lists:
            old = 20.0 * tf.linalg.matvec(tf.gather(self.keys, ix), q[0]).numpy()
            weights = prior + old
            if self.calibration is not None:
                known = np.bincount(reserve, minlength=len(self.names)).astype(np.int32)
                p = first_probabilities(
                    self.generator, z.numpy(), known[None, :], np.array([size])
                )[0]
                a = factors(cat.decks[ix], known, prior, count_prior, old, p)
                weights = prior + a @ self.coefficients[public_bins(len(reserve))]
        chosen = rng.choice(len(ix), size=k, p=softmax(weights))
        decks = ix[chosen]
        return [
            DeckList(tuple((int(i), int(n)) for i, n in cat.decks[d] if n), list_id=int(d))
            for d in decks
        ]

    def _generate(self, size, reserve, constrained, k, rng, z):
        if not 1 <= size <= 256:
            raise UnsupportedPosition('Unsupported main deck size')
        masks = [o.allowed for o in constrained]
        # A singleton effect mask is as strong as a known identity for deck construction.
        fixed = [*reserve, *(next(iter(mask)) for mask in masks if len(mask) == 1)]
        gen = self.generator
        known = np.bincount(fixed, minlength=gen.n).astype(np.int32)
        if (known > gen.caps).any():
            raise UnsupportedPosition('Evidence exceeds a card copy limit')
        rest = [mask for mask in masks if len(mask) > 1]
        if rest:
            available = Counter(
                {c: int(gen.caps[c] - known[c]) for mask in rest for c in mask if gen.support[0, c]}
            )
            if not feasible(available, rest):
                raise UnsupportedPosition('No supported cards satisfy the hidden object types')
        contexts = np.repeat(z.numpy(), k, axis=0)
        main = []
        # Rejection conditions the joint draw on all competing effect masks.
        for _ in range(8):
            need = k - len(main)
            draws = gen.main(
                contexts[:need], np.repeat(known[None, :], need, axis=0), np.full(need, size), rng
            )
            if not rest:
                main.extend(draws)
                break
            for row in draws:
                inventory = Counter(dict(pairs(row - known)))
                if feasible(inventory, rest):
                    main.append(row)
            if len(main) == k:
                break
        if not main:
            raise UnsupportedPosition('No generated list satisfied all effect masks')
        if len(main) < k:
            main.extend([main[j] for j in rng.integers(len(main), size=k - len(main))])
        return [DeckList(pairs(row)) for row in main]

    def _match_decks(self, first_game, size, reserve, constrained, z, k, rng):
        if self.match_model is None:
            raise ValueError('Load a match checkpoint to use game-one observations')
        fixed = [*reserve, *(next(iter(o.allowed)) for o in constrained if len(o.allowed) == 1)]
        masks = [o.allowed for o in constrained if len(o.allowed) > 1]
        confirmed = Counter(fixed)
        accepted = []
        for _ in range(8):
            try:
                rows = self.match_model.sample(
                    first_game, size, fixed, z.numpy(), k - len(accepted), rng
                )
            except ValueError as exc:
                raise UnsupportedPosition(str(exc)) from exc
            if not masks:
                return rows
            for row in rows:
                if feasible(Counter(dict(row.main)) - confirmed, masks):
                    accepted.append(row)
            if len(accepted) == k:
                break
        if not accepted:
            raise UnsupportedPosition('No match registration satisfies the hidden masks')
        if len(accepted) < k:
            accepted.extend(
                [accepted[i] for i in rng.integers(len(accepted), size=k - len(accepted))]
            )
        return accepted

    def _prepare(self, position, k, rng, limit, memory, rank_lists, first_game):
        if k < 1 or limit < 0:
            raise ValueError('Invalid sample budget')
        size, exposed, reserve = check_position(position, len(self.names))
        z, q, history = self.context(position, memory)
        unknown = [o for o in position.hidden if o.known is None]
        constrained = sorted(
            [o for o in unknown if o.allowed is not None], key=lambda o: len(o.allowed)
        )
        if first_game is not None:
            lists = self._match_decks(first_game, size, reserve, constrained, z, k, rng)
        elif self.generator is None:
            lists = self._retrieve(size, reserve, constrained, k, rng, limit, z, q, rank_lists)
        else:
            use = np.ones(k, bool)
            if self.calibration is not None:
                use = rng.random(k) < self.fractions[public_bins(len(reserve))]
            retrieved = []
            if not use.all():
                try:
                    retrieved = self._retrieve(
                        size, reserve, constrained, int((~use).sum()), rng, limit, z, q, rank_lists
                    )
                except UnsupportedPosition:
                    use[:] = True
            novel = []
            if use.any():
                try:
                    novel = self._generate(size, reserve, constrained, int(use.sum()), rng, z)
                except UnsupportedPosition:
                    if self.calibration is None:
                        raise
                    retrieved = self._retrieve(
                        size, reserve, constrained, k, rng, limit, z, q, rank_lists
                    )
                    use[:] = False
            direct, from_cat = iter(novel), iter(retrieved)
            lists = [next(direct if choose else from_cat) for choose in use]
            main = np.zeros((k, len(self.names)), np.int32)
            for i, row in enumerate(lists):
                for card, num in row.main:
                    main[i, card] = num
            extra = self.generator.side(np.repeat(z.numpy(), k, axis=0), main, rng)
            lists = [
                DeckList(row.main, pairs(side), row.list_id) for row, side in zip(lists, extra)
            ]
        return lists, z, history, exposed, reserve, constrained, unknown

    def sample_decks(
        self, position, k, rng, limit=256, *, memory=None, rank_lists=True, first_game=None
    ):
        """Draw complete lists. Limit and rank_lists affect the catalogue component only."""
        return self._prepare(position, k, rng, limit, memory, rank_lists, first_game)[0]

    def predict_deck(self, position, rng, *, draws=128, memory=None, first_game=None):
        """One representative whole list. Use sample_decks for stochastic predictions."""
        return representative(
            self.sample_decks(position, draws, rng, memory=memory, first_game=first_game)
        )

    def sample(self, position, k, rng, limit=256, *, memory=None, rank_lists=True, first_game=None):
        """Draw a deck per world, then allocate its main cards once without replacement.

        The legacy catalogue path uses limit and rank_lists. With a deck checkpoint,
        generation also supports lists absent from the training catalogue. In a later
        game of the same match, first_game selects the learned sideboarding model.
        """
        decks, z, history, exposed, reserve, constrained, unknown = self._prepare(
            position, k, rng, limit, memory, rank_lists, first_game
        )
        free = [o for o in unknown if o.allowed is None]
        m = self.model
        width = max(len(d.main) for d in decks)
        ids = np.zeros((k, width), np.int32)
        counts = np.zeros((k, width), np.int32)
        fixed_qty = Counter(reserve)
        pool = np.zeros_like(counts)
        for j, d in enumerate(decks):
            for col, (card, qty) in enumerate(d.main):
                ids[j, col] = card
                counts[j, col] = qty
                pool[j, col] = qty - fixed_qty[card]
        if (pool < 0).any() or np.any(counts.sum(1) - pool.sum(1) != len(reserve)):
            raise RuntimeError('Deck proposal lost confirmed copies')
        if all(d.list_id is not None for d in decks):
            keys = tf.gather(self.keys, [d.list_id for d in decks])
        else:
            keys = m.list_embeddings(self.cards, tf.constant(ids), tf.constant(counts, tf.float32))
        ctx = m.features(self.cards, tf.repeat(z, k, axis=0), keys, tf.constant(ids))
        hands = [list(position.known_hand) for _ in range(k)]
        known_objects = {o.key: o.known for o in position.hidden if o.known is not None}
        fixed = [*position.known_hand, *known_objects.values()]
        prefix = tf.zeros([k, 1, D], tf.float32)
        if fixed:
            # Treat confirmed hand/slot identities as already decoded. A
            # known library offset is reserved but is not a decoded hand slot.
            prefix += tf.reduce_sum(tf.gather(self.cards, fixed), axis=0)
        objects = [known_objects.copy() for _ in range(k)]
        hand_size = int(position.events[-1, 5])
        library_size = int(position.events[-1, 7])
        requests = constrained + free + [None] * (hand_size - len(position.known_hand))
        for i, obj in enumerate(requests):
            legal = pool.copy()
            if i < len(constrained):
                rest = [o.allowed for o in constrained[i + 1 :]]
                legal[~np.isin(ids, list(obj.allowed))] = 0
                for j in range(k):
                    inv = Counter(dict(zip(ids[j], pool[j])))
                    for col in np.flatnonzero(legal[j]):
                        c = ids[j, col]
                        inv[c] -= 1
                        if not feasible(inv, rest):
                            legal[j, col] = 0
                        inv[c] += 1
            if (legal.sum(axis=1) == 0).any():
                raise UnsupportedPosition('No valid continuation')
            category = tf.fill([k, 1], obj.zone if obj else HAND)
            origin = (
                tf.repeat(history[:, obj.origin : obj.origin + 1], k, axis=0)
                if obj and m.recurrent
                else tf.zeros([k, 1, MEMORY])
            )
            adjust = m.adjustments(
                ctx, category, prefix / 3.0, tf.fill([k, 1, 1], (len(fixed) + i) / 7.0), origin
            )
            logits = adjust[:, 0].numpy()
            probs = softmax(
                np.where(legal > 0, np.log(np.maximum(legal, 1).astype(float)) + logits, -np.inf)
            )
            cdf = probs.cumsum(axis=1)
            cdf /= cdf[:, -1:]
            cols = (cdf <= rng.random((k, 1))).sum(axis=1)
            taken = ids[np.arange(k), cols]
            if not np.all(legal[np.arange(k), cols] > 0):
                raise RuntimeError('Invalid sample')
            pool[np.arange(k), cols] -= 1
            prefix += tf.gather(self.cards, tf.convert_to_tensor(taken[:, None], tf.int32))
            for j, card in enumerate(taken):
                if obj:
                    objects[j][obj.key] = int(card)
                else:
                    hands[j].append(int(card))
        result = []
        for j, d in enumerate(decks):
            rest = np.repeat(ids[j], pool[j])
            lib = ordered_library(rest, library_size, dict(position.known_library), rng)
            census = Counter([*hands[j], *lib, *objects[j].values(), *exposed])
            expected = Counter(dict(d.main))
            if census != expected:
                raise RuntimeError('Sample violates deck conservation')
            result.append(Assignment(d.list_id, tuple(hands[j]), lib, objects[j], d))
        return result
