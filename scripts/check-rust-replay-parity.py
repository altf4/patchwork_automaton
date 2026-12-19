"""Compare standalone Rust projection and all actor feature arrays to Python."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from patchwork_automaton.replay.arena_hartford_native import Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder


def check(binary, config_path, mapping_path, captures):
    config = json.loads(config_path.read_text())
    encoder = NativeEncoder(config['encoder']['cards'])
    mapping = {int(k):v for k,v in json.loads(mapping_path.read_text()).items()}
    projector = Projector(mapping)
    totals = dict(captures=0, responses=0, atomic=0, informative=0, candidates=0)
    fingerprints = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (binary, config_path, mapping_path)}
    start = time.monotonic()
    for path in captures:
        doc = json.loads(path.read_text())
        result = subprocess.run([str(binary), 'project-document', str(config_path),
                                 str(mapping_path), str(path)], check=True,
                                stdout=subprocess.PIPE, text=True)
        rust = json.loads(result.stdout)
        for row, converted in zip(doc['responses'], rust, strict=True):
            prompt = None if row['prompt'] is None else doc['prompts'][row['prompt']]
            projection = projector.convert(row, doc['observations'][row['observation']], prompt)
            location = f'{path.name}: response {row["index"]}'
            assert projection.status == converted['status'], (location, projection.status, converted['status'])
            assert projection.detail == converted['detail'], (location, projection.detail, converted['detail'])
            assert len(projection.decisions) == len(converted['atoms']), (location, 'atomic count')
            totals['responses'] += 1
            informative = [a for a in projection.decisions if 1 < len(a.actions) and len(a.positives) < len(a.actions)]
            totals['atomic'] += len(projection.decisions)
            for atom, actual in zip(projection.decisions, converted['atoms'], strict=True):
                assert list(atom.positives) == actual['positives'], (location, 'labels', atom.positives, actual['positives'])
                assert atom.context == actual['context'], (location, 'context', atom.context, actual['context'])
            for atomic, (atom, actual) in enumerate(zip(projection.decisions, converted['records'], strict=True)):
                expected = atom.encode(encoder)
                for field in ('nodes', 'local', 'context'):
                    split, columns, values = getattr(expected, field)
                    rows = [list(zip(columns[a:b].tolist(), values[a:b].tolist(), strict=True))
                            for a,b in zip(split[:-1], split[1:], strict=True)]
                    assert len(rows) == len(actual[field]), (location, atomic, field, 'rows')
                    for i, (left, right) in enumerate(zip(rows, actual[field], strict=True)):
                        try:
                            np.testing.assert_array_equal(np.array(left, np.float64)[:, 0] if left else [],
                                                          np.array(right, np.float64)[:, 0] if right else [])
                            np.testing.assert_array_equal(np.array([v for _,v in left], np.float32),
                                                          np.array([v for _,v in right], np.float32))
                        except AssertionError as error:
                            raise AssertionError((location, atomic, field, i, left, right)) from error
                for field in ('roles', 'edges', 'refs', 'ref_values', 'identity_ids',
                              'identity_base_nodes', 'identity_roles', 'identity_context',
                              'board_nodes', 'action', 'kind'):
                    left, right = np.asarray(getattr(expected, field)), np.asarray(actual[field])
                    if left.size == right.size == 0:
                        continue
                    np.testing.assert_array_equal(left, right.astype(left.dtype), err_msg=f'{location}, atom{atomic}, {field}')
                for field, saved in [('source_group','ability_group_ids'), ('source_unique','ability_unique_ids')]:
                    np.testing.assert_array_equal(getattr(expected, saved), actual[field], err_msg=f'{location}: {field}')
                for left, right in zip(expected.semantic_audit, actual['audits'], strict=True):
                    assert (left is None) == (right is None), (location, 'semantic applicability')
                    if left is not None:
                        for key in ('family','status','key'):
                            assert left.get(key) == right.get(key), (location, key, left, right)
                if 1 < len(atom.actions) and len(atom.positives) < len(atom.actions):
                    totals['informative'] += 1
                    totals['candidates'] += len(atom.actions)
        totals['captures'] += 1
        print(json.dumps(dict(path=path.name, **totals)), flush=True)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p,sha in fingerprints.items()), 'Parity inputs changed during verification'
    return dict(success=True, **totals, seconds=time.monotonic()-start,
                feature_fingerprint=config['encoder']['fingerprint'],
                comparison='Exact labels, response coverage, sparse coordinates and float32 feature values; original provenance retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('config', type=Path)
    parser.add_argument('mapping', type=Path)
    parser.add_argument('captures', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.binary, args.config, args.mapping, args.captures)
    if args.output:
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print(json.dumps(result), flush=True)
