"""Pure data and inventory checks shared by inference and game workers."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .schema import (
    DECISION_EVENTS,
    EXILE,
    FACE,
    MAX_EVENTS,
    MAX_OBJECTS,
    MAX_SLOTS,
    STACK_A,
    STACK_B,
    E,
    S,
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
    decisions: bool = False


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
    limit = DECISION_EVENTS if position.decisions else MAX_EVENTS
    if events.ndim != 2 or events.shape[1] != E or not 1 <= len(events) <= limit:
        raise UnsupportedPosition(f'Expected a continuous public history of 1 to {limit} events')
    if board.ndim != 2 or board.shape[1] != 5 or len(board) > MAX_OBJECTS:
        raise UnsupportedPosition('Bad public object matrix')
    if not np.issubdtype(events.dtype, np.integer) or not np.issubdtype(board.dtype, np.integer):
        raise UnsupportedPosition('Only integer public observations are supported')
    if (events[:, S:] < 0).any() or (events[:, S:] >= ncards).any():
        raise UnsupportedPosition('Unknown event card ID')
    if (events[:, 5:9] < 0).any() or (events[:, 5:9] > 1000).any():
        raise UnsupportedPosition('Invalid hand or library size')
    if ((board[:, 1] < 1) | (board[:, 1] > (STACK_B if position.decisions else 10))).any() or (
        (board[:, 0] < 1) | (board[:, 0] >= ncards)
    ).any():
        raise UnsupportedPosition('Unknown public card or role')
    if position.decisions and not 1 <= events[-1, 1] <= 12:
        raise UnsupportedPosition('Unknown decision phase')
    if not position.decisions and events[-1, 1] not in (3, 11):
        raise UnsupportedPosition('First version scores main-one and end-step boundaries')
    hand, library = int(events[-1, 5]), int(events[-1, 7])
    owners = np.isin(board[:, 1], [1, 3, 5, 8, STACK_A])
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
