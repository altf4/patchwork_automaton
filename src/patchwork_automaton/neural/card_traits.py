"""Fixed-width, lossy card traits exported from evaluated typed RustMage rules.

Strings are identity lookups only. No Oracle text or language model participates
in feature generation or inference. Unknown identities retain a masked row.

Set PATCHWORK_CARD_TRAITS before starting Python to opt into another export.
It changes the encoder fingerprint, not the live engine or learned ID order.
"""
from importlib.resources import files
import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import MappingProxyType

from ..backends.rustmage import OBSERVATION_SCHEMA, RUSTMAGE_REVISION
from ..semantics import CardSemantics, Coverage


def _validate_manifest(manifest):
    if (manifest.get('rustmage_revision') != RUSTMAGE_REVISION
            or manifest.get('observation_schema') != OBSERVATION_SCHEMA):
        raise ValueError('Card traits do not match the pinned RustMage revision/schema; '
            'regenerate with python3 scripts/export-rustmage-card-traits.py')


def _validate_content(data):
    payload = dict(feature_names=data['feature_names'], aliases=data['aliases'], unknown_traits=data['unknown_traits'],
        cards=[(c['identity'], c['features'], c['mana_value']) for c in data['cards']])
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True,
        ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    if digest != data['manifest'].get('traits_sha256'):
        raise ValueError('Card trait contents do not match their manifest; '
            'regenerate with python3 scripts/export-rustmage-card-traits.py')


def _validate_export(data, names, unknown):
    """A static table can be newer than the runtime. Its column ABI cannot change."""
    manifest = data['manifest']
    if (data.get('schema') != 1 or manifest.get('schema') != 1
            or not re.fullmatch('[0-9a-f]{40}', manifest.get('rustmage_revision', ''))
            or not isinstance(manifest.get('observation_schema'), int)
            or manifest['observation_schema'] <= 0):
        raise ValueError('Unversioned RustMage card trait export')
    if (tuple(data['feature_names']) != names or tuple(data['unknown_traits']) != unknown
            or manifest['trait_width'] != len(names) or manifest['card_count'] != len(data['cards'])
            or manifest['feature_names_sha256'] != hashlib.sha256(
                json.dumps(names, separators=(',', ':')).encode()).hexdigest()):
        raise ValueError('Card trait export changes the feature layout or mask')
    if not data['cards'] or '' in data['aliases']:
        raise ValueError('Empty card catalogue or unmasked empty identity')
    for card in data['cards']:
        name = card['identity']
        if not name or data['aliases'].get(name, name) != name:
            raise ValueError('Card trait identity is not canonical')
        if (type(card['mana_value']) is not int or card['mana_value'] < 0
                or not all(math.isfinite(value) for value in card['features'])):
            raise ValueError(f'Invalid card trait values for {name}')
    _validate_content(data)


_DATA = json.loads(files('patchwork_automaton').joinpath('data/rustmage-card-traits.json').read_text())
PACKAGED_MANIFEST = MappingProxyType(_DATA['manifest'])
_validate_manifest(PACKAGED_MANIFEST)
_validate_content(_DATA)
PACKAGED_CARDS = tuple(c['identity'] for c in _DATA['cards'])
FEATURE_NAMES = tuple(_DATA['feature_names'])
TRAIT_WIDTH = len(FEATURE_NAMES)
UNKNOWN_TRAITS = tuple(_DATA['unknown_traits'])
if 'PATCHWORK_CARD_TRAITS' in os.environ:
    # Drop the old materialized table before decoding the replacement. Only
    # the frozen Hartford vocabulary and narrow descriptor provenance survive.
    del _DATA
    _DATA = json.loads(Path(os.environ['PATCHWORK_CARD_TRAITS']).read_bytes())
    _validate_export(_DATA, FEATURE_NAMES, UNKNOWN_TRAITS)

MANIFEST = MappingProxyType(_DATA['manifest'])
CARDS = tuple(c['identity'] for c in _DATA['cards'])
ALIASES = MappingProxyType(dict(_DATA['aliases']))
TRAITS = MappingProxyType({c['identity']: tuple(c['features']) for c in _DATA['cards']})
FACTS = MappingProxyType({c['identity']: MappingProxyType(dict(mana_value=c['mana_value'])) for c in _DATA['cards']})
_INDEX = {name: i + 1 for i, name in enumerate(CARDS)}
REGISTRY = MappingProxyType({name: CardSemantics(_INDEX[canonical], Coverage.PARTIAL)
    for name, canonical in ALIASES.items()})
registry = REGISTRY


def index_for(identity):
    return _INDEX.get(ALIASES.get(identity, identity), 0)


def traits_for(identity):
    return TRAITS.get(ALIASES.get(identity, identity), UNKNOWN_TRAITS)


def native_aliases(cards):
    """Resolve visible aliases without remapping any learned vocabulary entry.

    Some saved policies give a short face name its own ID. If both the short and
    combined names have IDs, retain each. If only one spelling is learned,
    other unambiguous spellings can share it. Never guess among multiple IDs.
    """
    if MANIFEST == PACKAGED_MANIFEST:
        return ALIASES
    names = set(cards)
    preferred = {}
    for name in names:
        canonical = ALIASES.get(name)
        if canonical and canonical not in names:
            preferred[canonical] = None if canonical in preferred else name
    return {name: name if name in names else preferred.get(target) or target
            for name, target in ALIASES.items()}


if len(CARDS) != len(set(CARDS)) or len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
    raise ValueError('Duplicate card trait identity or feature')
if any(len(v) != TRAIT_WIDTH for v in (*TRAITS.values(), UNKNOWN_TRAITS)):
    raise ValueError('Card trait width mismatch')
if any(c not in TRAITS for c in ALIASES.values()):
    raise ValueError('Unknown card trait alias target')
del _DATA
