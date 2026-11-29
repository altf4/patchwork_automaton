"""Run the standalone dual-checkpoint evaluator against real frozen receipt/admission code."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from unittest.mock import Mock, patch

import pytest


def test_paired_duel_can_resume_without_a_training_report(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    archive = next((p / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz'
                    for p in (repo, *repo.parents)
                    if (p / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz').exists()), None)
    if archive is None:
        pytest.skip('Requires frozen Control release')
    shutil.copytree(repo / 'src', tmp_path / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter='data')
    subprocess.run(['patch', '-p1', '-i', repo / 'scripts/experiment_f_game_skip.patch'],
                   cwd=tmp_path, check=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path, tmp_path/'src', repo, repo/'scripts'))))
    subprocess.run([sys.executable, __file__], cwd=tmp_path, env=env, check=True)


def exercise():
    from examples import train_native_ppo as trainer
    import evaluate_control_curriculum as duel

    root = Path('eval')
    focal_sha = '0' * 64
    domain = dict(seed=10, decks=['a', 'b'], block_id=0, evaluation_pool='weighted',
                  outcome_only=True, opponent_kind='frozen_neural')
    deals = [dict(domain, index=leg, learner_seat=leg//2, learner_deck=domain['decks'][leg//2],
                  opponent_deck=domain['decks'][1-leg//2], starting_player=f'P{leg%2}') for leg in range(4)]
    plan = duel.bind_deals(deals, focal_sha)
    assert all(r['learner_checkpoint_sha256'] == focal_sha and r['opponent_checkpoint_sha256'] == duel.CONTROL for r in plan)
    rejected = ('Traceback (most recent call last):\n'
                '  File "/project/src/patchwork_automaton/rl/standard_imitation.py", line 371, in play\n'
                '  File "/project/replay/runtime_213.py", line 128, in project_action\n'
                "ValueError: Unsupported schema-213 action fields: {'kind': 'example'}")
    games = [dict(r, status='win', winner_seat=0, draw=False, learner_won=r['learner_seat'] == 0,
                  playback_pipeline='direct', trajectories=[]) for r in plan]
    games[3].update(status='error', error=rejected, winner_seat=None, learner_won=None, draw=None)
    for game in games:
        trainer.pin_json(root/'handoffs'/f"game-{game['index']}.json", dict(row=game, sha256=trainer.digest_object(game)))
    # Any model access or resampling here would reroll an already completed deal.
    with patch.dict(sys.modules, {'patchwork_automaton.replay.experiment_d_training': Mock()}):
        summary = asyncio.run(duel.score_panel(root, plan, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
        resumed = asyncio.run(duel.score_panel(root, plan, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
        changed = duel.bind_deals(deals, '1' * 64)
        with pytest.raises(ValueError, match='Resume data changed'):
            asyncio.run(duel.score_panel(root, changed, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
    assert summary == resumed
    assert summary['scheduled'] == 4 and summary['skipped'] == 1
    assert summary['overall']['natural'] == 3 and summary['overall']['natural_score'] == 2/3
    assert summary['including_adjudicated']['games'] == 3
    assert summary['overall']['wins'] == 2 and summary['overall']['losses'] == 1
    assert json.loads((root/'skipped/game-000003.json').read_bytes())['skip_reason'] == 'unsupported_decision'


if __name__ == '__main__':
    exercise()
