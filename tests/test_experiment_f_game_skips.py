"""Exercise native game admission and endpoint scoring against the frozen training release."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest


def test_frozen_trainer_and_evaluator_game_skips(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    release = 'outputs/hartford-experiment-e-20261127/release/training.tar.gz'
    archive = next((p / release for p in (repo, *repo.parents) if (p / release).is_file()), None)
    if archive is None:
        pytest.skip('Requires the frozen Experiment E release')
    shutil.copytree(repo / 'src', tmp_path / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter='data')
    subprocess.run(['patch', '-p1', '-i', repo / 'scripts/experiment_f_game_skip.patch'], cwd=tmp_path, check=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path, tmp_path / 'src', repo))))
    subprocess.run([sys.executable, __file__], cwd=tmp_path, env=env, check=True)


def exercise():
    from examples import train_native_ppo as trainer
    # The frozen report imports the weighted deck generator to create schedules.
    # These four scheduled slots are supplied explicitly, as they are on resume.
    from unittest.mock import Mock, patch
    sampler = Mock(side_effect=AssertionError('Paused rounds cannot resample their schedule'))
    with patch.dict(sys.modules, {'patchwork_automaton.replay.experiment_d_training': sampler}):
        from patchwork_automaton.replay.experiment_e_training import paired_summary

    game = dict(index=4704, seed=832627004704, behavior_version=4, partition='training',
                outcome_only=True, learner_seat=0, opponent_kind='frozen_neural',
                opponent_version=4, opponent_checkpoint_sha256='a' * 64,
                intermediate_rewards='universal')
    row = dict(game, status='error', playback_pipeline='direct', trajectories=[], decisions=78)
    header = ('Traceback (most recent call last):\n'
              '  File "/project/src/patchwork_automaton/rl/standard_imitation.py", line 371, in play\n')
    unsupported = (header+'  File "/project/replay/runtime_213.py", line 128, in project_action\n'
                   "ValueError: Unsupported schema-213 action fields: {'kind': 'AnnounceSourceGraveyard'}\n")
    illegal = (header+'  File "/runtime/python/rustmage.py", line 279, in act\n'
              '  File "/runtime/python/rustmage.py", line 108, in _check_response\n'
              'rustmage.EngineError: IllegalAction\n')
    original = dict(row, error=unsupported)
    skipped = trainer.admit_game_row(original, game, 4)
    assert (skipped['status'], skipped['skip_reason']) == ('skipped', 'unsupported_decision')
    assert trainer.admit_game_row(dict(row,error=illegal), game,4)['skip_reason'] == 'illegal_response'
    assert original['status'] == 'error' and not original['trajectories']
    field = header+'  File "/project/replay/runtime_227.py", line 40, in context\n'
    assert trainer.skip_reason(dict(row,error=field+'pkg.UnsupportedInteraction: Unknown future stage')) == 'unsupported_decision'
    for trace in (unsupported.replace('play\n','start\n'), illegal.replace('IllegalAction','StaleRevision'),
                  illegal.replace('EngineError','CapacityError'), unsupported.replace('ValueError','OSError'),
                  field.replace('in context','in validate')+'pkg.UnsupportedInteraction: Unvalidated PR 687 observation'):
        with pytest.raises(RuntimeError):
            trainer.admit_game_row(dict(row,error=trace),game,4)
    for invalid in (dict(original,seed=100),dict(original,trajectories=[{}]),dict(original,playback_pipeline='python')):
        with pytest.raises(ValueError):
            trainer.admit_game_row(invalid,game,4)
    directory = Path('round-5')
    trainer.pin_json(directory/'handoffs/game-4704.json', dict(row=original, sha256=trainer.digest_object(original)))
    result_path = directory/'results/game-004704.json'
    trainer.pin_json(result_path, original)
    before = result_path.read_bytes()
    recovered = trainer.read_collection(directory,[game],4)
    assert recovered == {4704:original}
    assert json.loads((directory/'skipped/game-004704.json').read_bytes()) == skipped
    assert trainer.read_collection(directory,[game],4) == recovered and result_path.read_bytes() == before
    assert trainer.learning_rows([skipped], .5) == []
    cohort = trainer.counted_cohorts([skipped])
    assert (cohort['attempted_games'],cohort['skipped'],cohort['natural_terminal_games']) == (1,1,0)
    assert cohort['learner_losses'] == cohort['learner_wins'] == cohort['draws'] == 0
    assert cohort['skipped_partitions'] == {'training':1}

    common=dict(block_id=7, seed=46, learner_deck='a', decks=['a','b'])
    first=dict(common, learner_seat=0, starting_player='P0', status='win',draw=False,learner_won=True)
    second=dict(common, learner_seat=0, starting_player='P1', status='win',draw=False,learner_won=True)
    third=dict(common, learner_seat=1, starting_player='P0', status='win',draw=False,learner_won=False)
    last=dict(common, learner_seat=1, starting_player='P1', status='skipped')
    overall, by_deck = paired_summary([first,second,third,last],'weighted')
    assert (overall['games'],overall['wins'],overall['draws'],overall['losses']) == (3,2,0,1)
    assert overall['score'] == 2/3 and by_deck['a']['games'] == 3
    assert overall['score_ci95'] == pytest.approx([2/3,2/3])
    all_skipped, _ = paired_summary([dict(r,status='skipped') for r in (first,second,third,last)],'weighted')
    assert all_skipped['games'] == 0 and all_skipped['score_ci95'] is None and all_skipped['score'] is None
    with pytest.raises(ValueError, match='seat'):
        paired_summary([first,second,third],'weighted')


if __name__ == '__main__':
    exercise()
