"""Check the saved default/override training verification against the benchmark."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
SOURCE = ROOT.parent.parent / 'src/patchwork_automaton/neural/packed_rollouts.py'


def read(name):
    directory = RESULTS / name
    report = json.loads((directory / 'report.json').read_text())
    guard = json.loads((directory / 'guard-status.json').read_text())
    assert report['status'] == 'complete' and guard['status'] == 'exited' and guard['exit_code'] == 0
    assert all(report[k] for k in ('checkpoint_unchanged', 'games_unchanged',
                                   'trajectories_unchanged', 'source_unchanged',
                                   'experimental_files_unchanged'))
    return report


def decisions(name):
    result = []
    for line in (RESULTS / name / 'run.log').read_text().splitlines():
        try:
            update = json.loads(line).get('update', {})
        except ValueError:
            continue
        if update.get('phase') == 'guard_result':
            result.append(tuple(update[k] for k in ('epoch', 'attempt', 'accepted')) + (tuple(update['reasons']),))
    return result


def main():
    previous = read('single-1')
    default = read('default-default')
    override = read('default-override')
    assert default['training_games'] == 800 and default['training_samples'] == 64888
    assert override['training_games'] == 16 and override['training_samples'] == 1313
    assert default['result']['pipeline']['numerical_reader']['workers'] == 1
    assert override['result']['pipeline']['numerical_reader']['workers'] == 4
    assert default['initial'] == previous['initial'] and default['final']['rng'] == previous['final']['rng']
    assert default['checkpoint_sha256'] == previous['checkpoint_sha256']
    assert default['trajectory_sha256'] == previous['trajectory_sha256']
    assert decisions('default-default') == decisions('single-1')
    assert (default['result']['accepted_steps'], default['result']['critic_steps'], default['result']['rejected_epochs']) == (254, 157, 3)
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert default['source_files']['src/patchwork_automaton/neural/packed_rollouts.py'] == digest
    print(f"Default: one worker, {default['update_seconds']:.2f} s, 64,888 decisions; override: four workers. Guard decisions match.")


if __name__ == '__main__':
    main()
