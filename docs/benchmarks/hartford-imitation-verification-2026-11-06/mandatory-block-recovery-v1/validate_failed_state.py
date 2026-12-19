"""Replay only the failed identity once and retain its repaired game as selected.

Until the original failure, compare both policies on every identical native
private observation. Save the unsupported blocker prompt, verify the new answer
is an offered Block, and continue that same game without another replay.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def equal(first, second):
    if isinstance(first, np.ndarray):
        return isinstance(second, np.ndarray) and first.dtype == second.dtype and first.shape == second.shape and np.array_equal(first, second)
    if isinstance(first, dict):
        return isinstance(second, dict) and first.keys() == second.keys() and all(equal(first[k], second[k]) for k in first)
    if isinstance(first, (list, tuple)):
        return type(first) is type(second) and len(first) == len(second) and all(equal(a, b) for a, b in zip(first, second))
    if hasattr(first, '__dict__'):
        return type(first) is type(second) and equal(vars(first), vars(second))
    return type(first) is type(second) and first == second


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = json.loads(args.launch.read_text())
    recovery = launch['recovery']
    control = Path(recovery['control'])
    from examples import verify_hartford_imitation as driver
    from patchwork_automaton.baselines import hartford as new_module
    from patchwork_automaton.backends.rustmage import _plain
    from patchwork_automaton.errors import UnsupportedInteraction
    old_path = Path(recovery['original_project']) / 'src/patchwork_automaton/baselines/hartford.py'
    name = 'patchwork_automaton.baselines._original_hartford_for_recovery'
    spec = importlib.util.spec_from_file_location(name, old_path)
    old_module = importlib.util.module_from_spec(spec)
    sys.modules[name] = old_module
    spec.loader.exec_module(old_module)
    fixed_policy = new_module.HartfordBaseline
    old_output = Path(recovery['original_output'])
    new_output = Path(recovery['selected_output'])
    failed_id = recovery['failed_id']
    schedule = json.loads((old_output / 'teacher-schedule.json').read_text())
    planned = next(r for r in schedule if r['index'] == failed_id)
    original_directory = old_output / 'teacher-games' / f'game-{failed_id:06d}'
    old_outcome = json.loads((original_directory / 'outcome.json').read_text())
    if old_outcome['status'] != 'error' or 'No simple Standard response for blockers' not in old_outcome['error']:
        raise ValueError('The selected original failure is not the admitted blocker fault')
    capture = control / 'failed-blocker-state.json'
    proof = control / 'failed-state-validation.json'
    if capture.exists() or proof.exists() or (new_output / 'teacher-games' / f'game-{failed_id:06d}').exists():
        raise ValueError('Failed-state validation has already started; never replay automatically')

    class ComparingPolicy(fixed_policy):
        def __init__(self, deck):
            super().__init__(deck)
            self.original = old_module.HartfordBaseline(deck)

        def choose(self, observation):
            response = super().choose(observation)
            if capture.exists():
                return response
            try:
                original_response = self.original.choose(observation)
            except UnsupportedInteraction as error:
                if str(error) != 'No simple Standard response for blockers' or observation.decision.kind != 'blockers':
                    raise
                finite = [(_plain(option.constraints['action']), option.id)
                    for option in observation.decision.options if option.kind == 'finite']
                if any(action['kind'] == 'FinishBlockers' for action, _ in finite):
                    raise ValueError('The reproduced blocker prompt allows finishing')
                selected = [action for action, option in finite if option == response.option]
                if len(selected) != 1 or selected[0]['kind'] != 'Block':
                    raise ValueError('The repaired answer is not an offered legal Block')
                driver.write_once(capture, dict(old_exception=str(error), turn=observation.turn,
                    actor=observation.actor.value, decision_kind=observation.decision.kind,
                    raw=_plain(observation.native), selected_action=selected[0],
                    original_source_sha256=driver.sha256(old_path),
                    fixed_source_sha256=driver.sha256(Path(new_module.__file__)),
                    every_prior_teacher_response_exact=True))
            else:
                if response != original_response:
                    raise ValueError('The repair changed a previously supported teacher response')
            return response

    new_module.HartfordBaseline = ComparingPolicy
    try:
        result = driver.collect_one((planned, str(new_output / 'teacher-games')))
    finally:
        new_module.HartfordBaseline = fixed_policy
    if not capture.exists():
        raise ValueError('The original unsupported prompt was not reproduced')
    original, _, truncated = driver.read_frames(old_outcome['records_path'])
    repaired, _, _ = driver.read_frames(result['records_path'])
    if truncated or len(original) != old_outcome['samples'] or len(repaired) < len(original):
        raise ValueError('Original failure prefix is incomplete or repaired game ended too early')
    for index, (before, after) in enumerate(zip(original, repaired)):
        if not equal(before, after):
            raise ValueError(f'Repaired trajectory differs before the original failure at choice {index}')
    evidence = dict(status='passed', failed_id=failed_id, seed=planned['seed'],
        original_failure_path=str(original_directory / 'outcome.json'),
        original_failure_sha256=driver.sha256(original_directory / 'outcome.json'),
        original_prefix_frames=len(original), original_prefix_exact=True,
        original_failure_reproduced=True, legal_mandatory_block_verified=True,
        repaired_game_completed=True, selected_repaired_game=str(new_output / 'teacher-games' / f'game-{failed_id:06d}' / 'outcome.json'),
        repaired_outcome_sha256=driver.sha256(new_output / 'teacher-games' / f'game-{failed_id:06d}' / 'outcome.json'),
        captured_state_sha256=driver.sha256(capture), new_games=1,
        successful_games_replayed=0, result_status=result['status'],
        result_adjudicated=bool(result.get('adjudicated')))
    driver.write_once(proof, evidence)
    print(json.dumps(evidence), flush=True)


if __name__ == '__main__':
    main()
