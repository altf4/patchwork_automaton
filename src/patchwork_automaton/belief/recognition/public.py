"""Only public observations can enter the recognition model. A is the target seat."""

import numpy as np

from ..schema import S, MAX_OBJECTS, SCALE

QUEUES = (
    'unknown',
    'Ladder',
    'Play',
    'Constructed_Event_2026',
    'Traditional_Ladder',
    'Traditional_Cons_Event_2026',
)
# Sequence entries are the observed name, kind of public event, and turn.
WINDOW = 32
PAST = 32
OUR = 16
BOARD = 40
CHANNELS = (0, 2, 4, 6)
VERSION = 1


def queue_id(name):
    if name is None:
        return 0
    if name not in QUEUES:
        raise ValueError('Unknown queue. Use None if the event type is unavailable.')
    return QUEUES.index(name)


def stream(events, ends, starts):
    """Last changed physical names on the target's play, stack, grave and exile channels.

    Only the prefix up to each query contributes. A channel records one change per
    revision. These are soft observations, never additional hard copy constraints.
    """
    ends = np.asarray(ends, dtype=np.int64)
    starts = np.asarray(starts, dtype=np.int64)
    cols = events[:, np.array(CHANNELS) + S]
    row, col = np.nonzero(cols >= 4)
    result = np.zeros((len(ends), WINDOW, 3), np.int16)
    if not len(row):
        return result
    ix = np.searchsorted(row, ends, side='right')[:, None] - np.arange(WINDOW, 0, -1)
    before = ix < 0
    ix = np.maximum(ix, 0)
    which = row[ix]
    kind = col[ix]
    result[:, :, 0] = cols[which, kind]
    result[:, :, 1] = kind + 1
    result[:, :, 2] = np.minimum(127, events[which, 0])
    result[before | (which < starts[:, None])] = 0
    return result


def bag(ids, width):
    """The same ordering and truncation are applied to live and recorded inputs."""
    a = np.zeros(width, np.int16)
    tokens = sorted(ids, reverse=True)[:width]
    a[: len(tokens)] = tokens
    return a


def encode(position, n, size, exposed, *, game=1, queue=None, first=None):
    """Make the live features. Earlier game evidence must be from the same observer."""
    if not isinstance(game, (int, np.integer)) or game < 1:
        raise ValueError('Supply a positive game number')
    if first is not None:
        if game == 1:
            raise ValueError('Cannot condition the first game on an earlier game')
        first.validate(n)
    e = np.asarray(position.events, dtype=np.int32)
    side = [int(c) for c, r, *_ in position.board if r in (2, 4, 6, 7, 12) and c >= 4]
    return dict(
        seen=bag(exposed, BOARD)[None].astype(np.int32),
        ours=bag(side, OUR)[None].astype(np.int32),
        seq=stream(e, [len(e) - 1], [0]).astype(np.int32),
        state=e[-1:, :S].copy(),
        extra=np.asarray([[size, min(3, game), queue_id(queue)]], np.int32),
        first=bag(first.opponent if first is not None else (), PAST)[None].astype(np.int32),
        friends=bag(first.ours if first is not None else (), PAST)[None].astype(np.int32),
    )


def check_inventory(exposed, size, vocab):
    if (
        size < 1
        or len(exposed) > MAX_OBJECTS
        or len(exposed) > size
        or any(c < 4 or c >= vocab for c in exposed)
    ):
        raise ValueError('Invalid public evidence')


def numeric_scale():
    return np.asarray(SCALE, np.float32)
