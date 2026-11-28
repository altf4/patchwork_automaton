"""Optional, seeded reservations of individual physical Standard card identities."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from types import MappingProxyType

from .tactical_standard_pool import standard_role_cards


RULE = 'sha256-standard-oracle-id-v1'
IDENTITY_AXES = ('card_identity_only', 'structure_and_card_identity',
                 'card_combination_and_card_identity', 'structure_and_card_combination_and_card_identity')
AXIS_WITH_IDENTITY = dict(zip(('neither', 'structure_only', 'card_combination_only', 'both'), IDENTITY_AXES))


def _digest(payload):
    canonical = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(canonical).hexdigest()


class CardIdentityHoldout:
    """Map the same identity to the same bucket across all families and datasets."""

    def __init__(self, seed):
        if type(seed) is not int:
            raise ValueError('Card identity holdout seed must be an integer')
        self.seed = seed
        by_name = {}
        identities = {}
        for card in standard_role_cards():
            types = card.type_line.split(' — ')[0].split()
            if 'Basic' in types and 'Land' in types:
                by_name[card.name] = 'training'
                continue
            bucket = int(_digest([RULE, seed, card.oracle_id])[:16], 16) % 100
            part = 'test' if bucket < 5 else 'validation' if bucket < 10 else 'training'
            by_name[card.name] = part
            identities[card.oracle_id] = part
        self.by_name = MappingProxyType(by_name)
        self._counts = Counter(identities.values())
        self._assignments_sha = _digest(sorted(identities.items()))

    @property
    def receipt(self):
        return dict(rule=RULE, seed=self.seed, validation_percent=5, test_percent=5,
                    eligible_identities=sum(self._counts.values()), identities_by_bucket=dict(self._counts),
                    assignments_sha256=self._assignments_sha)

    def combine(self, part, axis, names):
        """Apply every reservation in both decks to a prospective structural split."""
        if part is None:
            return None, None
        try:
            reservations = {self.by_name[name] for name in set(names)} - {'training'}
        except KeyError as error:
            raise ValueError(f'Unknown native card in identity holdout: {error.args[0]}') from error
        if not reservations:
            return part, axis
        if len(reservations) > 1:
            return None, None
        identity_part = reservations.pop()
        if part != 'training' and part != identity_part:
            return None, None
        return identity_part, AXIS_WITH_IDENTITY[axis]


@lru_cache(maxsize=8, typed=True)
def card_holdout(seed):
    return None if seed is None else CardIdentityHoldout(seed)


def holdout_from_manifest(manifest):
    if 'card_identity_holdout' not in manifest:
        return None
    receipt = manifest['card_identity_holdout']
    if not isinstance(receipt, dict) or type(receipt.get('seed')) is not int:
        raise ValueError('Missing or invalid card identity holdout receipt')
    policy = card_holdout(receipt['seed'])
    if receipt != policy.receipt:
        raise ValueError('Card identity assignments differ from the pinned holdout receipt')
    return policy
