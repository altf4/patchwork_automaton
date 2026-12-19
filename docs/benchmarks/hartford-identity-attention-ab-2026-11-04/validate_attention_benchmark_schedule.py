"""Read-only supplemental schedule proof for the frozen attention benchmark.

Use the original project-v2 on PYTHONPATH. This does not alter the benchmark,
its frozen script, production state or outcomes. It writes one new proof file.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main(args):
    if args.output.exists():
        raise FileExistsError('Preserve existing supplemental proof')
    from patchwork_automaton.neural.devices import configure_runtime
    configure_runtime('cpu', hide_gpu=True)
    from examples import train_hartford_ppo as driver
    expected_driver = args.original_project / 'examples/train_hartford_ppo.py'
    if Path(driver.__file__).resolve() != expected_driver.resolve():
        raise ValueError('Supplemental proof must use the original frozen driver')
    checkpoint = args.checkpoint
    pins = {str(p): sha(p) for p in checkpoint.iterdir() if p.is_file()}
    pins[str(expected_driver)] = sha(expected_driver)
    pins[str(Path(__file__).resolve())] = sha(__file__)
    state = read(checkpoint / 'state.json')
    number = state['round'] + 1
    config = state['config']
    planned = driver.planned_training(config, number)
    for game in planned:
        if game['opponent_kind'] == 'frozen_neural':
            version = game['opponent_version']
            external = config['fork']['external_opponents'].get(str(version))
            policy = (Path(external['path']) if external else checkpoint.parent / f'round-{version:04d}') / 'policy.keras'
            digest = sha(policy)
            if external and digest != external['hashes']['policy.keras']:
                raise ValueError('Frozen opponent policy changed')
            pins[str(policy)] = digest
            game['opponent_checkpoint_sha256'] = digest
    schedule = args.results.parent / 'schedule.json'
    pins[str(schedule)] = sha(schedule)
    if read(schedule) != planned:
        raise ValueError('Retained schedule differs from the original frozen planner')
    result_files = sorted(args.results.glob('game-*.json'))
    pins.update({str(p): sha(p) for p in result_files})
    rows = driver.read_collection(args.results.parent, planned, state['round'])
    if len(rows) != 1000 or set(rows) != {g['index'] for g in planned}:
        raise ValueError('Exactly the 1000 scheduled outcomes are required')
    ordered = [rows[g['index']] for g in planned]
    training = [g for g in ordered if g['partition'] == 'training']
    holdout = [g for g in ordered if g['partition'] == 'validation']
    if len(training) != 800 or len(holdout) != 200:
        raise ValueError('Training/whole-game holdout split changed')
    trajectory_pins = {t['path']: t['sha256'] for g in ordered for t in g['trajectories']}
    for path, digest in trajectory_pins.items():
        if sha(path) != digest:
            raise ValueError('Saved trajectory changed: ' + path)
    pins.update(trajectory_pins)
    benchmark_path = args.benchmark / 'result.json'
    benchmark = read(benchmark_path)
    request = read(args.benchmark / 'request.json')
    pins[str(benchmark_path)] = sha(benchmark_path)
    pins[str(args.benchmark / 'request.json')] = sha(args.benchmark / 'request.json')
    if not benchmark.get('passed') or not benchmark.get('numerical_equivalence_passed'):
        raise ValueError('Benchmark did not pass')
    if Path(request['checkpoint']).resolve() != checkpoint.resolve() or Path(request['games']).resolve() != args.results.resolve():
        raise ValueError('Benchmark used different checkpoint or outcomes')
    original_model = args.original_project / 'src/patchwork_automaton/neural/compact_attention_model.py'
    if Path(request['original_source']).resolve() != original_model.resolve():
        raise ValueError('Benchmark reference source is not original project-v2')
    pins[str(original_model)] = sha(original_model)
    training_pins = {t['path']: t['sha256'] for g in training for t in g['trajectories']}
    required_pins = {str(p): pins[str(p)] for p in result_files}
    required_pins.update({str(p): pins[str(p)] for p in checkpoint.iterdir() if p.is_file()})
    required_pins.update(training_pins)
    required_pins[str(original_model)] = sha(original_model)
    samples = sum(t['samples'] for g in training for t in g['trajectories'])
    initial = None
    checked = []
    for group in ('implementations', 'full_update'):
        if set(benchmark[group]) != {'reference', 'candidate'}:
            raise ValueError('Both benchmark implementations and full updates required')
        for variant, item in benchmark[group].items():
            if not item['passed'] or item['input_games'] != 800 or item['input_samples'] != samples:
                raise ValueError('Benchmark input counts differ from validated schedules')
            if item['production_updates'] != 0 or item['new_games'] != 0:
                raise ValueError('Benchmark unexpectedly performed production work')
            if initial is None:
                initial = item['initial_state']
            if item['initial_state'] != initial:
                raise ValueError('Benchmark variants did not restore identical model/Adam/RNG')
            if item['checkpoint_round'] != state['round']:
                raise ValueError('Benchmark checkpoint round differs')
            recorded = item['artifact_hashes_before_and_after']
            if any(recorded.get(path) != digest for path, digest in required_pins.items()):
                raise ValueError('Benchmark artifact pins differ from schedule proof')
            for path, digest in recorded.items():
                if sha(path) != digest:
                    raise ValueError('Benchmark input changed after the test: ' + path)
            checked.append(group + '/' + variant)
    for item in benchmark['cpu_implementations'].values():
        if not item['passed']:
            raise ValueError('CPU inference benchmark failed')
        for path, digest in item['artifact_hashes_before_and_after'].items():
            if sha(path) != digest:
                raise ValueError('CPU benchmark input changed after the test: ' + path)
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Supplemental proof changed an input: ' + path)
    evidence = dict(passed=True, kind='attention-benchmark-original-schedule-proof-v1',
        benchmark=str(benchmark_path), benchmark_sha256=pins[str(benchmark_path)],
        benchmark_script_sha256=request['script_sha256'], original_driver=str(expected_driver),
        checkpoint_round=state['round'], validated_round=number, collection_games=1000,
        training_games=800, whole_game_holdouts=200, training_samples=samples,
        checked_benchmark_workers=checked, exact_initial_model_adam_rng=True,
        original_schedule_and_outcomes_validated=True, artifact_hashes_before_and_after=pins,
        new_games=0, production_updates=0, original_benchmark_modified=False)
    with args.output.open('x') as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({k:v for k,v in evidence.items() if k != 'artifact_hashes_before_and_after'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-project', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--benchmark', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args())
