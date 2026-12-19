"""Exact old/new packing parity on the retained twenty acceptance games.

No games, model construction, fitting, or original artifact writes occur here.
Both the old eager reference and the new streaming implementation have a scoped
8 GiB virtual-address-space ceiling; the original limit is restored afterwards.
"""
import argparse
import gc
import json
from pathlib import Path
import resource
from types import SimpleNamespace

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = json.loads(args.launch.read_text())
    base = Path(launch['output'])
    control = Path(launch['recovery']['control'])
    target = control / 'packing-validation.json'
    if target.exists():
        raise ValueError('Retained-input packing validation already completed; verify instead of rerunning')
    from examples import verify_hartford_imitation as driver
    from patchwork_automaton.neural import compact_identity, compact_standard
    from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
    root = base / 'acceptance-v1'
    data = json.loads((root / 'dataset.json').read_text())
    expected = driver.schedule(742611060000, smoke=True)
    if len(data['games']) != 20:
        raise ValueError('Expected the exact twenty retained acceptance games')
    inputs = {str(root / 'dataset.json'): driver.sha256(root / 'dataset.json')}
    inputs.update({row['records_path']: row['records_sha256'] for row in data['games']})
    original_limit = resource.getrlimit(resource.RLIMIT_AS)
    with driver.bounded_host_preparation() as legacy_limit:
        records = {'training': [], 'validation': []}
        old_kinds, old_games = [], []
        for row, planned in zip(data['games'], expected):
            driver.validate_teacher_row(row, planned)
            items, _, _ = driver.read_frames(row['records_path'])
            records[row['partition']].extend(item['record'] for item in items)
            if row['partition'] == 'validation':
                old_kinds.extend(item['action_kind'] for item in items)
                old_games.extend([row['index']] * len(items))
        old = {partition: compact_identity.pack(rows) for partition, rows in records.items()}
        counts = {partition: len(rows) for partition, rows in records.items()}
        del records, items
        HostMemoryReclaimer().release('legacy_acceptance_reference_packed')
    if resource.getrlimit(resource.RLIMIT_AS) != original_limit:
        raise ValueError('Legacy reference did not restore its address-space limits')
    new_train, new_held, new_kinds, new_games, metadata = driver.prepare_teacher_arrays(
        SimpleNamespace(output=root, seed=742611060000, smoke=True))
    current = {'training': new_train, 'validation': new_held}
    comparisons = {}
    for partition in old:
        if old[partition].keys() != current[partition].keys():
            raise ValueError('Packed array names differ')
        for name, first in old[partition].items():
            second = current[partition][name]
            if first.dtype != second.dtype or first.shape != second.shape or not np.array_equal(first, second):
                raise ValueError('Packing changed values/order/dtype: ' + partition + '/' + name)
        comparisons[partition] = dict(arrays=len(old[partition]), decisions=counts[partition],
            encoded_bytes=sum(v.nbytes for v in old[partition].values()),
            array_hashes=driver.packed_array_hashes(old[partition]), all_values_bitwise_equal=True)
    if not np.array_equal(np.asarray(old_kinds), new_kinds) or not np.array_equal(np.asarray(old_games), new_games):
        raise ValueError('Streaming changed holdout action labels or whole-game identities')
    if resource.getrlimit(resource.RLIMIT_AS) != original_limit:
        raise ValueError('Streaming preparation did not restore its address-space limits')
    for name, digest in inputs.items():
        if driver.sha256(name) != digest:
            raise ValueError('Retained acceptance input changed: ' + name)
    proof = dict(status='passed', games=20, new_games=0, training_updates=0,
        model_constructions=0, input_hashes=inputs, comparisons=comparisons,
        heldout_labels_and_game_order_exact=True, legacy_virtual_limit_bytes=legacy_limit,
        streaming_virtual_limit_bytes=metadata['host_preparation_virtual_limit_bytes'],
        address_space_limit_before=list(original_limit), address_space_limit_after=list(resource.getrlimit(resource.RLIMIT_AS)),
        address_space_limit_restored=True, maximum_encoded_bytes=metadata['maximum_encoded_bytes'],
        source_hashes={str(Path(module.__file__)): driver.sha256(module.__file__)
                       for module in (driver, compact_identity, compact_standard)})
    del old, current, new_train, new_held
    gc.collect()
    driver.write_once(target, proof)
    print(json.dumps(dict(status='passed', result=str(target), sha256=driver.sha256(target))), flush=True)


if __name__ == '__main__':
    main()
