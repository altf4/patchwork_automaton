"""Run the standalone dual-checkpoint evaluator against real frozen receipt/admission code."""
import asyncio
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from unittest.mock import Mock, patch

import pytest


def test_control_alias_follows_promotion_and_existing_runs_keep_their_opponent(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import evaluate_control_curriculum as duel

    old = tmp_path / 'experiment-e-round-0050'
    promoted = tmp_path / 'experiment-g-post-training'
    old.mkdir()
    promoted.mkdir()
    recipe = old / 'training-manifest.json'
    recipe.write_text('{"config": {"seed": 43}}')
    monkeypatch.setattr(duel, 'TRAINING_MANIFEST', duel.sha(recipe))
    monkeypatch.setattr(duel, 'MANIFEST', hashlib.sha256(b'encoder').hexdigest())
    ids = {}
    for directory in (old, promoted):
        (directory / 'policy.keras').write_bytes(directory.name.encode())
        (directory / 'policy.manifest.json').write_bytes(b'encoder')
        ids[directory] = duel.sha(directory / 'policy.keras')
        files = {'policy.keras': ids[directory], 'policy.manifest.json': duel.MANIFEST}
        card = dict(policy_sha256=ids[directory], files=files)
        if directory == promoted:
            card['evaluation'] = dict(recipe=f'../{old.name}/{recipe.name}', recipe_sha256=duel.sha(recipe))
        duel.pin(directory / 'base-model.json', card)
    monkeypatch.setattr(duel, 'CONTROL', ids[old])
    alias = tmp_path / 'control'
    alias.symlink_to(promoted.name, target_is_directory=True)
    monkeypatch.setattr(duel, 'default_control_dir', lambda: alias)
    fresh = tmp_path / 'new-run'
    model = promoted / 'policy.keras'
    assert duel.resolve_control(None, fresh) == (model, ids[promoted], duel.read(recipe))
    with pytest.raises(ValueError, match='requested checkpoint'):
        duel.resolve_control(None, fresh, ids[old])

    historical = tmp_path / 'historical-run'
    duel.pin(historical / 'protocol.json', dict(opponent_checkpoint_sha256=ids[old]))
    assert duel.resolve_control(None, historical)[:2] == (old / 'policy.keras', ids[old])
    with pytest.raises(ValueError, match='already in this directory'):
        duel.resolve_control(alias, historical, ids[promoted])

    duel.pin(fresh / 'protocol.json', dict(opponent_checkpoint_sha256=ids[promoted], opponent_release=promoted.name))
    alias.unlink()
    alias.symlink_to(old.name, target_is_directory=True)
    assert duel.resolve_control(None, fresh)[:2] == (model, ids[promoted])
    recipe.write_text('{}')
    with pytest.raises(ValueError, match='recipe differs'):
        duel.resolve_control(None, fresh)


def test_weighted_only_resume_preserves_originals_and_rejects_unrelated_changes(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import evaluate_control_curriculum as duel
    from run_control_curriculum_10x import pin_recipe

    recipe = dict(weighted_panel_games=1000, deals_sha256=duel.DEALS_SHA256, seed=43)
    original = dict(recipe, deals_sha256=duel.PREVIOUS_DEALS_SHA256, ten_deck_panel_games=2000)
    recipe_path = tmp_path / 'protocol.json'
    duel.pin(recipe_path, original)
    with pytest.raises(ValueError, match='Resume data changed'):
        pin_recipe(recipe_path, dict(recipe, seed=44))
    original_bytes = recipe_path.read_bytes()
    pin_recipe(recipe_path, recipe)
    pin_recipe(recipe_path, recipe)
    assert (tmp_path/'before-weighted-only/protocol.json').read_bytes() == original_bytes
    assert duel.read(recipe_path) == recipe

    root = tmp_path/'head-to-head'
    protocol = dict(driver_sha256='new-driver', scoring_source_sha256='new-scorer',
                    deal_sha256=duel.DEALS_SHA256, schedules={'weighted': 'weighted-schedule'}, opponent='Control')
    old_protocol = dict(protocol, driver_sha256=duel.PREVIOUS_DRIVER_SHA256,
                        scoring_source_sha256=duel.PREVIOUS_SCORER_SHA256, deal_sha256=duel.PREVIOUS_DEALS_SHA256,
                        schedules={'weighted': 'weighted-schedule', 'ten-deck': 'retired-schedule'})
    p = root/'protocol.json'
    duel.pin(p, old_protocol)
    old_protocol_hash = duel.sha(p)
    with pytest.raises(ValueError, match='Resume data changed'):
        duel.pin_evaluation_protocol(p, dict(protocol, schedules={'weighted': 'other-deals'}))
    duel.pin_evaluation_protocol(p, protocol)
    duel.pin_evaluation_protocol(p, protocol)
    assert duel.sha(root/'before-weighted-only/protocol.json') == old_protocol_hash
    assert set(duel.read(p)['schedules']) == set(duel.read(p)['deal_sha256']) == {'weighted'}

    # Legacy 1,000-game receipts stay tied to their original protocol; a different
    # game count or schedule may never take over partially collected games.
    legacy_path = tmp_path/'legacy-1k/protocol.json'
    legacy = dict(protocol, driver_sha256=duel.WEIGHTED_1K_DRIVER_SHA256)
    duel.pin(legacy_path, legacy)
    duel.pin_evaluation_protocol(legacy_path, protocol)
    assert duel.read(legacy_path) == legacy
    with pytest.raises(ValueError, match='Resume data changed'):
        duel.pin_evaluation_protocol(legacy_path, dict(protocol, deal_sha256={'weighted':duel.WEIGHTED_10K_DEALS_SHA256}))

    completed = tmp_path / 'historical-10k/protocol.json'
    expanded = dict(protocol, deal_sha256={'weighted': duel.WEIGHTED_10K_DEALS_SHA256})
    duel.pin(completed, dict(expanded, driver_sha256=duel.EXPERIMENT_G_DRIVER_SHA256))
    original_hash = duel.sha(completed)
    duel.pin_evaluation_protocol(completed, expanded)
    assert duel.sha(completed) == original_hash
    assert duel.read(completed.parent / 'driver-continuations/new-driver.json')['original_protocol_sha256'] == original_hash
    with pytest.raises(ValueError, match='Resume data changed'):
        duel.pin_evaluation_protocol(completed, dict(expanded, opponent='different release'))

    weighted = {'scheduled': 1000, 'score': .5}
    for path, extra, previous_extra in ((root/'completion.json', {'protocol_sha256': duel.sha(p)},
                                         {'protocol_sha256': old_protocol_hash}), (tmp_path/'completion.json', {}, {})):
        result = dict(success=True, panels={'weighted': weighted}, **extra)
        old = dict(success=True, panels={'weighted': weighted, 'ten-deck': {'scheduled': 2000}}, **previous_extra)
        duel.pin(path, old)
        with pytest.raises(ValueError, match='Resume data changed'):
            duel.pin_completion(path, dict(result, panels={'weighted': {'scheduled': 250}}))
        duel.pin_completion(path, result)
        duel.pin_completion(path, result)
        assert duel.read(path) == result
        assert duel.read(path.parent/'before-weighted-only/completion.json') == old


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


def test_selfplay_samples_distinct_deals_and_balances_seats(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import evaluate_control_curriculum as duel

    def sampler(config, pool):
        return [dict(seed=config['seed'] + block, block_id=block, learner_seat=seat, starting_player=start)
                for block in range(250) for seat in (1, 0) for start in ('P1', 'P0')]

    games = duel.selfplay_schedule({}, 5000, 1337, sampler)
    assert len({r['seed'] for r in games}) == 5000
    for seat in (0, 1):
        for start in ('P0', 'P1'):
            assert sum(r['learner_seat'] == seat and r['starting_player'] == start for r in games) == 1250
    assert duel.selfplay_schedule({}, 257, 1337, sampler) == games[:257]


def test_expanded_schedule_keeps_original_deals_and_crosses_all_2500_blocks(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    engine = next((p/'.worktrees/hartford-intermediate-rewards' for p in repo.parents
                   if (p/'.worktrees/hartford-intermediate-rewards').is_dir()), None)
    if engine is None:
        pytest.skip('Requires the frozen weighted Control sampler and deck catalog')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (engine/'src', repo/'scripts'))))
    subprocess.run([sys.executable, __file__, '--weighted-schedule', engine.parents[1]],
                   cwd=tmp_path, env=env, check=True)


def check_expanded_schedule(workspace):
    from patchwork_automaton.baselines import family_decks
    from patchwork_automaton.replay.experiment_e_training import paired_deals
    import evaluate_control_curriculum as duel

    manifest = duel.read(workspace/'replays/numpy/base-models/experiment-e-round-0050/training-manifest.json')
    assert duel.sha(family_decks.__file__) == manifest['source']['src/patchwork_automaton/baselines/family_decks.py']
    config = manifest['config']
    catalog = workspace/'outputs/hartford-experiment-d-diagnostics-20261126/receipts/family-decks.json'
    config['family_deck_catalog'] = str(catalog)
    original = duel.weighted_schedule(config, 1000, paired_deals)
    extended = duel.weighted_schedule(config, 10000, paired_deals)
    assert len(extended) == 10000 and extended[:1000] == original
    assert len({row['index'] for row in extended}) == len(extended)
    blocks = defaultdict(list)
    for row in extended:
        assert row['evaluation_pool'] == 'weighted' and row['deck_catalog'] == 'family'
        assert row['learner_deck'] == row['decks'][row['learner_seat']]
        assert row['opponent_deck'] == row['decks'][1 - row['learner_seat']]
        blocks[row['block_id']].append(row)
    assert len({row['seed'] for row in extended}) == len(blocks) == 2500
    for rows in blocks.values():
        assert len(rows) == 4
        assert len({(r['seed'],tuple(r['decks']),tuple(r['deck_variants'])) for r in rows}) == 1
        assert {(r['learner_seat'],r['starting_player']) for r in rows} == {(0,'P0'),(0,'P1'),(1,'P0'),(1,'P1')}


def exercise():
    from examples import train_native_ppo as trainer
    import evaluate_control_curriculum as duel

    root = Path('eval')
    focal_sha = '0' * 64
    opponent_sha = '2' * 64
    domain = dict(seed=10, decks=['a', 'b'], block_id=0, evaluation_pool='weighted',
                  outcome_only=True, opponent_kind='frozen_neural')
    deals = [dict(domain, index=leg, learner_seat=leg//2, learner_deck=domain['decks'][leg//2],
                  opponent_deck=domain['decks'][1-leg//2], starting_player=f'P{leg%2}') for leg in range(4)]
    plan = duel.bind_deals(deals, focal_sha, opponent_sha)
    assert all(r['learner_checkpoint_sha256'] == focal_sha and r['opponent_checkpoint_sha256'] == opponent_sha for r in plan)
    rejected = ('Traceback (most recent call last):\n'
                '  File "/project/src/patchwork_automaton/rl/standard_imitation.py", line 371, in play\n'
                '  File "/project/replay/runtime_213.py", line 128, in project_action\n'
                "ValueError: Unsupported schema-213 action fields: {'kind': 'example'}")
    games = [dict(r, status='win', winner_seat=0, draw=False, learner_won=r['learner_seat'] == 0,
                  playback_pipeline='direct', trajectories=[]) for r in plan]
    games[0]['blunders'] = dict(version=1, events=[dict(seat='P0', kind='self_removal')])
    games[1]['blunders'] = dict(version=1, events=[])
    games[3].update(status='error', error=rejected, winner_seat=None, learner_won=None, draw=None)
    for game in games:
        trainer.pin_json(root/'handoffs'/f"game-{game['index']}.json", dict(row=game, sha256=trainer.digest_object(game)))
    # Any model access or resampling here would reroll an already completed deal.
    with patch.dict(sys.modules, {'patchwork_automaton.replay.experiment_d_training': Mock()}):
        summary = asyncio.run(duel.score_panel(root, plan, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
        resumed = asyncio.run(duel.score_panel(root, plan, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
        measured = asyncio.run(duel.score_panel(root, plan, 'weighted', Path('no-model'), Path('no-control'),
                                                1, .5, blunders=True))
        changed = duel.bind_deals(deals, '1' * 64, opponent_sha)
        with pytest.raises(ValueError, match='Resume data changed'):
            asyncio.run(duel.score_panel(root, changed, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
        changed_opponent = duel.bind_deals(deals, focal_sha, duel.CONTROL)
        with pytest.raises(ValueError, match='Resume data changed'):
            asyncio.run(duel.score_panel(root, changed_opponent, 'weighted', Path('no-model'), Path('no-control'), 1, .5))
    assert summary == resumed
    assert measured['blunders']['learner']['blunders_per_game'] == .5
    assert measured['blunders']['opponent']['blunders_per_game'] == 0
    assert measured['blunders']['coverage'] == dict(scheduled_games=4, scored_games=2, incomplete_games=1,
                                                    unavailable_games=1)
    assert summary['scheduled'] == 4 and summary['skipped'] == 1
    assert summary['overall']['natural'] == 3 and summary['overall']['natural_score'] == 2/3
    assert summary['including_adjudicated']['games'] == 3
    assert summary['overall']['wins'] == 2 and summary['overall']['losses'] == 1
    assert json.loads((root/'skipped/game-000003.json').read_bytes())['skip_reason'] == 'unsupported_decision'


if __name__ == '__main__':
    if sys.argv[1:2] == ['--weighted-schedule']:
        check_expanded_schedule(Path(sys.argv[2]))
    else:
        exercise()
