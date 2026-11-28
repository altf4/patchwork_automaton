"""Seat-scoped starting-list evidence used by Hartford v7."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import lru_cache

import numpy as np

from ..neural import card_traits
from ..neural.compact_dispatch import DECKLIST as VERSION
from .tactical_standard_pool import standard_role_cards

SCHEMA = 1
STATUS = ('hidden', 'partial', 'complete')
ARM_STATUS = {
    'Control': ('hidden', 'hidden'),
    'A': ('complete', 'hidden'),
    'B': ('complete', 'complete'),
    'C': ('complete', 'partial'),
}
ARRAYS = ('deck_status', 'deck_splits', 'deck_card_ids', 'deck_copy_counts')


def check_mode(mode):
    if not isinstance(mode, str) or mode not in ARM_STATUS:
        raise ValueError(f'Unknown decklist visibility mode {mode!r}')
    return mode


def _name_key(name):
    return ' // '.join(' '.join(face.split()).casefold().replace('’', "'") for face in name.split('//'))


@lru_cache(maxsize=4)
def deck_identities(cards):
    """Resolve printed faces to physical registration identities in the parent vocabulary."""
    lookup = {name: index for index, name in enumerate(cards, 1)}
    result = {_name_key(name): index for name, index in lookup.items()}
    candidates = defaultdict(set)
    for physical in standard_role_cards():
        for face in physical.faces:
            candidates[_name_key(face.name)].add(physical.name)
    # An ambiguous back face alone cannot identify a physical starting card.
    for face, possible in candidates.items():
        result[face] = lookup.get(next(iter(possible)), 0) if len(possible) == 1 else 0
    for alias, target in card_traits.ALIASES.items():
        key = _name_key(alias)
        if key not in result:
            result[key] = result.get(_name_key(target), 0)
    return result


def deck_identity_id(lookup, name):
    return lookup.get(_name_key(name), 0) if isinstance(name, str) else 0


def seat_arrays(raw, mode, identity_id):
    """Accept only the observation prepared for this seat and this arm."""
    view = raw.get('decklist_visibility')
    if (not isinstance(view, Mapping) or type(view.get('version')) is not int
            or view['version'] != SCHEMA or view.get('mode') != mode):
        raise ValueError(f'Missing or mismatched decklist visibility for arm {mode}')
    splits, ids, counts, statuses = [0], [], [], []
    for side, expected in zip(('own', 'opponent'), ARM_STATUS[mode], strict=True):
        summary = view.get(side)
        if not isinstance(summary, Mapping) or summary.get('status') != expected:
            raise ValueError(f'Incorrect {side} deck status for arm {mode}')
        cards = summary.get('cards')
        if not isinstance(cards, (list, tuple)) or (expected == 'hidden' and cards):
            raise ValueError(f'Invalid {side} deck pairs for arm {mode}')
        if expected == 'complete' and not cards:
            raise ValueError(f'Empty {side} starting deck')
        by_id = Counter()
        for pair in cards:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('Expected a starting card identity and positive copy count')
            name, copies = pair
            if not isinstance(name, str) or type(copies) is not int or copies <= 0:
                raise ValueError('Invalid starting card identity or copy count')
            card = identity_id(name)
            if not card:
                raise ValueError(f'Starting card outside model catalogue: {name!r}')
            by_id[card] += copies
        for card, copies in sorted(by_id.items()):
            if copies > np.iinfo(np.int32).max:
                raise ValueError('Deck copy count exceeds the packed integer range')
            ids.append(card)
            counts.append(copies)
        splits.append(len(ids))
        statuses.append(STATUS.index(expected))
    return dict(zip(ARRAYS, (np.asarray(values, np.int32) for values in
                            (statuses, splits, ids, counts)), strict=True))
