"""Replay an entire tactical dataset and recompute its solver labels on native games."""
import argparse
import json
from pathlib import Path

from patchwork_automaton.replay.tactical_setup import Setup, apply_action, replay_setup


def _same(left, right):
    # JSON normalizes the score tuple to a list when datasets are serialized.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _check_witness(game, raw, solution):
    witness = solution['witness']
    if not witness or witness[0] not in solution['accepted_actions']:
        raise ValueError('Principal variation starts outside accepted root moves')
    labels = {}
    for label in solution['labels']:
        size = len(label['prefix'])
        if size in labels or size >= len(witness) or label['prefix'] != witness[:size]:
            raise ValueError('Duplicate label or prefix outside principal variation')
        labels[size] = label
    for step, action in enumerate(witness):
        if raw['outcome'] is not None:
            raise ValueError('Principal variation continues beyond terminal result')
        label = labels.get(step)
        if label and (raw['actor'] != label['actor'] or raw['decision'] != label['decision']
                      or action not in label['accepted_actions']):
            raise ValueError('Principal variation fails accepted action or prompt check')
        raw = apply_action(game, raw, action)
    return raw


def verify(manifest_path, runtime):
    from patchwork_automaton.replay.tactical_dataset import (
        VERSION, RecordValidator, file_hash, grade, runtime_fingerprint,
    )

    manifest_path = Path(manifest_path)
    if manifest_path.is_dir():
        manifest_path /= 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['version'] != VERSION or not _same(runtime_fingerprint(runtime), manifest['runtime']):
        raise ValueError('Runtime fingerprint differs from the generated dataset')
    records_path = (manifest_path.parent / manifest['records_file']).resolve()
    if not records_path.is_relative_to(manifest_path.parent.resolve()):
        raise ValueError('Dataset records must be inside the manifest directory')
    if file_hash(records_path) != manifest['records_sha256']:
        raise ValueError('Dataset records checksum mismatch')
    if file_hash(manifest_path.parent / 'coverage.json') != manifest['coverage_sha256']:
        raise ValueError('Dataset coverage checksum mismatch')
    from patchwork_automaton.replay.tactical_holdout import holdout_from_manifest
    validator = RecordValidator(holdout_from_manifest(manifest))
    with records_path.open() as stream:
        for index, line in enumerate(stream, start=1):
            record = json.loads(line)
            try:
                setup = Setup.from_dict(record['setup'])
                with replay_setup(runtime, setup) as (game, raw):
                    result = grade(record['family'], game, raw, runtime=runtime, setup=setup, **manifest['solver'])
                    if result['status'] != 'verified' or not _same(result, record['solution']):
                        raise ValueError('Fresh native search disagrees with stored solution')
                    validator.check(record, setup, raw, result)
                    _check_witness(game, raw, result)
            except (KeyError, TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f'Invalid tactical record on line {index}: {error}') from error
    validator.check_size(manifest)
    if 'challenge' in manifest:
        from patchwork_automaton.replay.tactical_challenges import verify_challenge
        verify_challenge(runtime, manifest, records_path)
    return dict(verified_records=sum(validator.counts.values()), independent_parents=len(validator.parents),
                families=dict(validator.counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Dataset directory or manifest.json')
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest, args.runtime), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
