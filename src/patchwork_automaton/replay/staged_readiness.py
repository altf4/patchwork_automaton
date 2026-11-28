"""Validate and bind training eligibility to an immutable conversion."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .runtime_227 import ACTION_CONTRACT, FEATURE_RUNTIME_REVISION, RUNTIME_SCHEMA


PROTOCOL = 'arena-staged-training-v1'
RECEIPT_NAME = 'training-readiness.json'
RUNTIME = dict(revision=FEATURE_RUNTIME_REVISION, schema=RUNTIME_SCHEMA, action_contract=ACTION_CONTRACT)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def jsonlines(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def inside(root, relative):
    path = (root/relative).resolve()
    require(path.is_relative_to(root), f'Output artifact outside dataset: {relative}')
    return path


def verify_training_receipt(path, dataset):
    receipt_path = path.with_name(RECEIPT_NAME)
    require(receipt_path.is_file(), 'No verified PR 687 training-readiness receipt for this dataset')
    receipt = load(receipt_path)
    require(receipt.get('protocol') == PROTOCOL and receipt.get('success') is True,
            'Invalid staged training-readiness receipt')
    require(receipt.get('dataset_sha256') == digest(path), 'Training-readiness receipt does not match the dataset')
    feature_runtime = dataset['encoder'].get('staged_runtime', {})
    require(receipt.get('runtime') == RUNTIME and all(feature_runtime.get(k) == v for k, v in RUNTIME.items())
            and receipt.get('encoder_fingerprint') == dataset['encoder']['fingerprint'],
            'Training-readiness receipt does not match the PR 687 feature contract')
    require(receipt.get('converter_sha256') == dataset['producer']['binary_sha256'],
            'Training-readiness receipt does not match the converter')
    require(receipt.get('coverage', {}).get('captures') == dataset['captures']
            and receipt['coverage'].get('responses') == dataset['counts']['responses']
            and receipt['coverage'].get('informative_decisions') == dataset['counts']['informative_atomic'],
            'Training-readiness receipt does not match the recorded coverage')
    return receipt


def audit_dataset(dataset_path, source_dir, context, *, allow_prefix=False):
    """Verify source coverage and response weights from ledgers and actual arrays."""
    from .train_hartford_native import arrays_at

    root = dataset_path.parent.resolve()
    data = load(dataset_path)
    config = load(root/'config.json')
    require(all(data.get(k) == v for k, v in config.items()), 'Dataset and converter configurations differ')
    stage = data['encoder']['staged_runtime']
    require(all(stage.get(k) == v for k,v in RUNTIME.items()), 'Dataset is not for the pinned PR 687 contract')
    for name, key in (('dataset.json','source_dataset_sha256'),
                      ('captures.jsonl.gz','source_capture_ledger_sha256'),
                      ('arena-native-replays.jsonl.gz','source_archive_sha256'),
                      ('arena-card-map.json.gz','source_card_map_sha256'),
                      ('capture_partitions.npy','split_sha256')):
        require(data[key] == digest(source_dir/name), f'Source digest mismatch: {name}')
    if context is None:
        require(allow_prefix and data['context_sha256'] is None, 'Causal context supplement required')
    else:
        require(digest(context) == data['context_sha256'], 'Causal context supplement mismatch')
    records = list(jsonlines(source_dir/'captures.jsonl.gz'))
    source = load(source_dir/'dataset.json')
    require(len(records) == source['captures'] and (allow_prefix or data['captures'] == len(records)),
            'Full capture ledger coverage is required')
    require(0 < data['captures'] <= len(records), 'Invalid capture count')
    partitions = np.load(source_dir/'capture_partitions.npy', allow_pickle=False)
    require(partitions.shape == (len(records),) and np.isin(partitions, [0,1]).all(), 'Invalid original split')
    expected_shards = {item['path']:item for item in data['shards']}
    expected_expansions = {item['path']:item['sha256'] for item in data['payment_expansions']}
    require(len(expected_shards) == len(data['shards'])
            and len(expected_expansions) == len(data['payment_expansions']), 'Duplicate output receipt')
    match_partitions = {}
    for row, part in zip(records, partitions, strict=True):
        for match in row['match_ids']:
            require(match_partitions.setdefault(match,int(part)) == part, 'Original split leaks a match')

    totals = Counter()
    chunk_size = data['chunk_captures']
    for start in range(0, data['captures'], chunk_size):
        index = start//chunk_size
        chunk_path = Path(f'chunks/{index:05}')
        chunk = inside(root, chunk_path)
        receipt = load(chunk/'receipt.json')
        require(receipt['chunk'] == index and receipt['config_sha256'] == data['config_sha256'],
                f'Chunk configuration mismatch: {index}')
        coverage = chunk/'coverage.jsonl.gz'
        expansions = chunk/'payment-expansions.jsonl.gz'
        expansion_path = (chunk_path/expansions.name).as_posix()
        require(digest(coverage) == receipt['ledger_sha256'], f'Coverage digest mismatch: {index}')
        require(digest(expansions) == receipt['expansions_sha256'] == expected_expansions.pop(expansion_path, None),
                f'Expansion digest mismatch: {index}')
        expected = {}
        source_chunk = records[start:min(start+chunk_size,data['captures'])]
        rows = iter(jsonlines(coverage))
        for record in source_chunk:
            for response in range(record['records']):
                row = next(rows,None)
                require(row is not None and (row['capture'], row['response']) == (record['index'],response),
                        f'Missing or unordered response coverage: {record["index"]}/{response}')
                require(0 <= row['informative'] <= row['atomic'], 'Inconsistent response counts')
                if row['informative']:
                    expected[(record['index'],response)] = row['informative']
                totals['responses'] += 1
                totals['atomic'] += row['atomic']
        require(next(rows,None) is None, f'Unexpected responses in coverage chunk {index}')
        capture_start = source_chunk[0]['index']
        capture_end = source_chunk[-1]['index']
        counts, weights = Counter(), Counter()
        previous = {}
        for shard in receipt['shards']:
            require(expected_shards.pop(shard['path'],None) == shard, 'Shard differs from the completed manifest')
            directory = inside(root, shard['path'])
            require(directory.parent == chunk, 'Shard outside its capture chunk')
            require({p.name for p in directory.glob('*.npy')} == set(shard['files']), 'Unexpected shard array names')
            for name, item in shard['files'].items():
                require(Path(name).name == name and digest(directory/name) == item['sha256'],
                        f'Shard array digest mismatch: {directory/name}')
            arrays = arrays_at(directory)
            size = shard['samples']
            capture, response, atomic = (arrays[k] for k in ('capture','response','atomic'))
            part = {'training':0,'validation':1}[shard['partition']]
            require(size == len(capture) == len(response) == len(atomic) == len(arrays['action']),
                    'Shard provenance length differs')
            require(np.all((capture >= capture_start) & (capture <= capture_end)) and np.all(partitions[capture] == part),
                    'Shard has an invalid capture or changed partition')
            for key in ('sample_weight','nodes_values','local_values','context_values','ref_values'):
                require(np.isfinite(arrays[key]).all(), f'Nonfinite values in {directory}: {key}')
            for c,r,a,w in zip(capture,response,atomic,arrays['sample_weight'],strict=True):
                key = (int(c),int(r))
                current = (*key,int(a))
                require(previous.get(part,(-1,-1,-1)) < current, 'Packed choices are duplicate or unordered')
                previous[part] = current
                counts[key] += 1
                weights[key] += float(w)
            totals[shard['partition']] += size
        require(dict(counts) == expected, 'Packed decisions do not match response coverage')
        require(all(abs(v-1.) < 2.e-6 for v in weights.values()), 'Response loss weights do not sum to one')
    require(not expected_shards and not expected_expansions, 'Output manifest contains unaudited files')
    total = totals['training'] + totals['validation']
    require(totals['training'] and totals['validation'] and total == data['counts']['informative_atomic'],
            'Both partitions must contain verified informative decisions')
    require(all(totals[k] == data['counts'][k] for k in ('responses','atomic')), 'Total coverage differs')
    return dict(captures=data['captures'], responses=totals['responses'], informative_decisions=total,
                training=totals['training'], validation=totals['validation'], atomic=totals['atomic'])
