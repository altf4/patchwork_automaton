"""Per-model static feature tables for the isolated two-policy evaluation.

There is no ambient override. The 30k model uses its original bundled export.
Only the exact refreshed vocabulary may use the second table. Both encoders
still construct and verify their manifests through the normal v6 code.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

OLD_VOCAB = '9996971cf1962d9ad5512e7879d4ab848545814a8edb82c3d4765aadb3e96fc1'
NEW_VOCAB = 'bb96dabde8302e6cdf226523a137dba4afb34922aa48bffbefbe4d79520485ad'
CANDIDATE_CONFIG = 'ac9b338f7db9576f11283f6c7eb60bb7b376e6a2618754e6e7495b8b5008269c'
OLD_FP = '39fa9c6a597eba1c7fd862056541305ad64e4258790d1dc106b457fef3e73499'
NEW_FP = 'e045ce35ae41651784e1b104fdcdafd42b880d94a6d204e9a804f5a3edf464de'
STATIC = ('aliases', 'traits', 'mana_values', 'unknown_traits')


@lru_cache(maxsize=2)
def select(cards):
    if 'PATCHWORK_CARD_TRAITS' in os.environ:
        raise RuntimeError('A process-wide trait override is forbidden in mixed evaluation')
    vocab = hashlib.sha256(json.dumps(cards, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    if vocab == OLD_VOCAB:
        return None
    if vocab != NEW_VOCAB:
        raise ValueError('Unrecognized model vocabulary for this paired evaluation')
    raw = (Path(__file__).resolve().parents[4] / 'input/encoder.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != CANDIDATE_CONFIG:
        raise ValueError('The training encoder changed after admission')
    cfg = json.loads(raw)
    if cfg['encoder']['fingerprint'] != NEW_FP or tuple(cfg['encoder']['cards']) != cards:
        raise ValueError('Refreshed encoder and model have different identities')
    return {k: cfg[k] for k in STATIC}, cfg['encoder']['base']['card_traits']
