"""Pinned tabletop Standard cards available in the Hartford RustMage runtime."""
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import re


BASIC_MANA = dict(zip('WUBRG', ('Plains', 'Island', 'Swamp', 'Mountain', 'Forest')))
_ASSET = 'tactical-standard-cards.json.gz'
_ORDINARY = re.compile(r'(?:\{(?:\d+|[WUBRG])\})+')


@dataclass(frozen=True, slots=True)
class CardFace:
    name: str
    type_line: str
    mana_cost: str
    oracle_text: str
    power: int | None
    toughness: int | None


@dataclass(frozen=True, slots=True)
class StandardCard:
    """Use the native name to build decks. Face-specific rules default to the front face."""
    name: str
    oracle_id: str
    layout: str
    type_line: str
    mana_cost: str
    mana_value: int
    oracle_text: str
    power: int | None
    toughness: int | None
    keywords: tuple[str, ...]
    combat_keywords: tuple[str, ...]
    lands: tuple[str, ...]
    ordinary_cost: bool
    combat_profile: str
    faces: tuple[CardFace, ...]

    @property
    def passive(self):
        """The card has a reviewed class of mechanics for the closed combat family."""
        return bool(self.combat_profile)


@lru_cache(maxsize=1)
def _registry():
    with files('patchwork_automaton').joinpath('data', _ASSET).open('rb') as resource:
        with gzip.open(resource, 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
    info = data['provenance']
    rows = data['cards']
    encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    if len(rows) != info['standard_cards'] or hashlib.sha256(encoded).hexdigest() != info['pool_sha256']:
        raise ValueError('Standard card projection disagrees with its recorded inventory')
    cards = []
    for row in rows:
        face = CardFace(**row['front'])
        symbols = re.findall(r'\{([^}]+)\}', face.mana_cost)
        colors = {part for symbol in symbols for part in symbol.split('/')}
        cards.append(StandardCard(
            name=row['name'], oracle_id=row['oracle_id'], layout=row['layout'],
            type_line=face.type_line, mana_cost=face.mana_cost, mana_value=row['mana_value'],
            power=face.power, toughness=face.toughness, oracle_text=face.oracle_text,
            keywords=tuple(row['keywords']), combat_keywords=tuple(row['combat_keywords']),
            lands=tuple(land for pip, land in BASIC_MANA.items() if pip in colors),
            ordinary_cost=_ORDINARY.fullmatch(face.mana_cost) is not None, combat_profile=row['combat_profile'],
            faces=(face, *(CardFace(**other) for other in row['other_faces'])),
        ))
    return info, tuple(cards)


@lru_cache(maxsize=8)
def _check_runtime(directory):
    info = _registry()[0]
    pin = json.loads((directory / 'runtime-pin.json').read_bytes())
    relative = 'data/catalogue-identities.json'
    with (directory / relative).open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (pin['revision'] != info['revision'] or pin['files'][relative] != info['catalogue_sha256']
            or actual != info['catalogue_sha256']):
        raise ValueError('The combat and role registry requires the pinned RustMage Standard catalogue')


def standard_role_cards(runtime=None):
    """All legal physical native cards, in stable canonical-name order."""
    if runtime is not None:
        _check_runtime(Path(runtime).resolve())
    return _registry()[1]


@lru_cache(maxsize=1)
def _creatures():
    return tuple(card for card in standard_role_cards() if card.layout == 'normal' and card.ordinary_cost
                 and 'Creature' in card.type_line.split(' — ')[0].split() and card.power is not None
                 and card.toughness is not None)


def standard_combat_pool(runtime=None):
    """Fixed-stat, normal-layout creatures with mana costs payable by basics.

    Filter on .passive when using the exact closed combat solver. Other families
    can evaluate cards with active abilities through their own native horizons.
    """
    if runtime is not None:
        _check_runtime(Path(runtime).resolve())
    return _creatures()


def standard_pool_provenance():
    """Receipt identifying the source facts, native catalogue, and projected rows."""
    return dict(_registry()[0])
