"""Read-only integrity gate for the complete exact-role cache."""
import json
import patchwork_automaton.neural as neural

root = '/home/altf4/benchmarks/standard-action-roles-20261030'
neural.__path__.insert(0, root + '/modules')
from examples.train_cached_standard_role_ab import load_cache

cache, train, validation = load_cache(root + '/cache-full-600x240-cp200-v5-sidecar')
print(json.dumps(dict(status='verified', train_targets=len(train),
    validation_targets=len(validation),
    sidecar_sha256=cache['raw_role_sidecar']['sha256'],
    consumed_rows=cache['raw_role_sidecar']['consumed_rows'],
    trajectory_hashes=len(cache['raw_role_sidecar']['trajectory_sha256']),
    shards=len(cache['shards'])), sort_keys=True), flush=True)
