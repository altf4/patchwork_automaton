"""Static rules vocabulary and RustMage counter names for the native encoder.

The packaged dictionary fixes the input column order used by saved policies.
"""
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json
import re


def snake(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()


@lru_cache(maxsize=1)
def metadata():
    blob = files('patchwork_automaton').joinpath('data/arena-state-metadata.json.gz').read_bytes()
    data = json.loads(gzip.decompress(blob))
    data['sha256'] = hashlib.sha256(blob).hexdigest()
    return data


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

KEYWORD_BITS = {'flying': 0, 'reach': 1, 'haste': 2, 'vigilance': 3, 'defender': 4,
                'flash': 5, 'lifelink': 6, 'deathtouch': 7, 'trample': 8,
                'first strike': 9, 'double strike': 10, "can't block": 11,
                'hexproof': 12, 'indestructible': 13, "can't be blocked": 14,
                'menace': 15, 'changeling': 19, 'skulk': 20, 'split second': 31,
                'decayed': 37, 'wither': 45, 'riot': 48, 'rebound': 49}
