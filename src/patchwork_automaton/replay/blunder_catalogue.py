"""The typed RustMage projection used by gameplay observers."""

from collections.abc import Mapping
from functools import lru_cache
import gzip
from importlib.resources import files
import json


_REVISION = '91a7111f4d2557fb9a7f92c8d194b979c158ba67'
_CATALOGUE_SHA256 = '7e1feba52a8579f039ae1f129c3f8b590d8d922a989b3c44b19ad7aeae671a05'
_CATALOGUE_VERSION = 'b56ca2fdc323813eb5751bcd116a3fbbddbf20e7a97c224f24e354b88da9fc4a'


@lru_cache(maxsize=1)
def asset():
    data = files('patchwork_automaton').joinpath('data/blunder-spell-effects.json.gz')
    with data.open('rb') as resource, gzip.open(resource, 'rt', encoding='utf-8') as stream:
        projection = json.load(stream)
    if (projection['format'] != 1 or projection['rustmage_revision'] != _REVISION
            or projection['catalogue_sha256'] != _CATALOGUE_SHA256
            or projection['catalogue_version'] != _CATALOGUE_VERSION):
        raise ValueError('Blunder effects require the pinned RustMage catalogue')
    return projection


def _with_aliases(records):
    aliases = {}
    ambiguous = set()
    for entry in records.values():
        name = entry['name']
        if name in aliases and aliases[name] != entry:
            ambiguous.add(name)
        aliases[name] = entry
    return {name: entry for name, entry in aliases.items() if name not in ambiguous} | records


@lru_cache(maxsize=1)
def spell_registry():
    return _with_aliases(asset()['cards'])


def spell_definition(name):
    return spell_registry().get(name)


@lru_cache(maxsize=1)
def _definitions():
    return _with_aliases(asset()['definitions'])


def definition(name):
    return _definitions().get(name)


def token_identity(obj):
    token = obj.get('token')
    return token.get('factory_identity') if isinstance(token, Mapping) else None


def object_definition(obj):
    if obj.get('temporary_copy') or obj.get('copy_recipe') or obj.get('face_down'):
        return None
    return definition(token_identity(obj) or obj.get('card') or obj.get('name'))
