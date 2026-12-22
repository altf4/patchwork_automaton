"""Static rules vocabulary and RustMage counter names for the native encoder.

The packaged dictionary fixes the input column order used by saved policies.
"""
from functools import lru_cache
import re

from ._arena_metadata import read_metadata


def snake(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


@lru_cache(maxsize=1)
def metadata():
    return read_metadata('arena-state-metadata.json')


def counter_name(name):
    return {'P1P1': 'plus_one', 'M1M1': 'minus_one'}.get(name, snake(name))


COUNTERS = tuple(sorted({counter_name(name) for key, name in metadata()['counter_types'].items()
                         if int(key) != 0}))


def normalize_runtime_counters(counters):
    """Flatten RustMage's named counters into the model vocabulary."""
    result = dict(counters or {})
    named = result.pop('named', None) or []
    if isinstance(named, dict):
        named = named.items()
    for name, amount in named:
        result[counter_name(name)] = amount
    return result
