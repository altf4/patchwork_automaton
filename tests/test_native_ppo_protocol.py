"""Protocol admission, censored outcomes and interrupted publication recovery."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from examples.train_native_ppo import cleanup_own_trajectories, read_collection
from patchwork_automaton.hartford.native_ppo_experiment import (
    CHECKPOINT_FILES, digest_object, hashes, learning_rows, pin_json, planned,
    restore_report, verify_historical,
)
from patchwork_automaton.rl.hartford_evaluation import atomic_json, sha256


def config(smoke=False):
    return dict(seed=442611150000, warmup_seed=442611250000, rounds=1 if smoke else 50,
                warmup_games=40 if smoke else 2000, games_per_round=40 if smoke else 1000,
                smoke=smoke)


def test_formal_schedule_preserves_diverse_quotas_and_disjoint_partitions():
    settings = config()
    seen = set()
    for number in range(1, 51):
        rows = planned(settings, number)
        assert Counter(row['partition'] for row in rows) == {'training': 800, 'validation': 200}
        assert Counter(row['opponent_version'] for row in rows) == {
            number-1: 580, 1025: 100, 1050: 100, 1075: 100, None: 120}
        assert len({row['learner_deck'] for row in rows}) == 10
        assert len({row['seed'] for row in rows}) == 1000
        assert not seen.intersection(row['seed'] for row in rows)
        seen.update(row['seed'] for row in rows)
    for number in (1, 2):
        rows = planned(settings, number, warmup=True)
        assert {row['behavior_version'] for row in rows} == {0}
        assert Counter(row['opponent_version'] for row in rows)[0] == 580
        assert not seen.intersection(row['seed'] for row in rows)
        seen.update(row['seed'] for row in rows)


def test_smoke_is_disposable_and_contains_all_opponent_classes_in_both_partitions():
    settings = config(smoke=True)
    for warmup in (False, True):
        rows = planned(settings, 1, warmup=warmup)
        assert len(rows) == 40
        assert Counter(row['partition'] for row in rows) == {'training': 32, 'validation': 8}
        assert Counter(row['opponent_version'] for row in rows) == {
            0: 20, 1025: 4, 1050: 4, 1075: 4, None: 8}
        for partition in ('training', 'validation'):
            assert {row['opponent_version'] for row in rows if row['partition'] == partition} == {
                0, 1025, 1050, 1075, None}
    with pytest.raises(ValueError, match='outside'):
        planned(settings, 2)


def test_censored_games_are_preserved_but_never_become_terminal_targets():
    rows = [dict(seed=1, status='win', partition='training', trajectories=[dict(path='one', reward=1.)]),
            dict(seed=2, status='draw', partition='training', trajectories=[dict(path='two', reward=0.)]),
            dict(seed=3, status='draw', partition='validation', adjudicated=True,
                 reason='wall_clock_timeout', trajectories=[dict(path='three', reward=0.)])]
    original = deepcopy(rows)
    usable = learning_rows(rows, .5)
    assert rows == original and len(rows) == 3
    assert [row['seed'] for row in usable] == [1, 2]
    assert usable[1]['trajectories'][0]['reward'] == 0.
    assert usable[0]['trajectories'][0]['game_id'] == 1
    assert usable[0]['trajectories'][0]['policy_temperature'] == .5


def test_completed_handoff_is_recovered_and_tampering_rejected(tmp_path):
    planned_row = dict(index=7, seed=9007, learner_seat=0, learner_deck='deck', opponent_kind='scripted')
    trajectory = tmp_path / 'samples.pkl.gz'
    trajectory.write_bytes(b'preserved trajectory bytes')
    row = dict(planned_row, behavior_version=0, status='win', winner_seat=0,
               trajectories=[dict(path=str(trajectory), reward=1., player=0, deck='deck')], actions=['a'])
    pin_json(tmp_path / 'handoffs/game-7.json', dict(row=row, sha256=digest_object(row)))
    adopted = read_collection(tmp_path, [planned_row], 0)
    assert adopted[7]['actions'] is None
    assert adopted[7]['trajectories'][0]['sha256'] == sha256(trajectory)
    assert (tmp_path / 'results/game-000007.json').is_file()
    published = dict(adopted[7], worker_pid=1234, worker_cpu_seconds=.1)
    atomic_json(tmp_path / 'results/game-000007.json', published)
    adopted = {7: published}
    assert read_collection(tmp_path, [planned_row], 0) == adopted
    trajectory.write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        read_collection(tmp_path, [planned_row], 0)


def fake_checkpoint(path, state):
    path.mkdir(parents=True)
    for name in CHECKPOINT_FILES:
        if name != 'state.json':
            (path / name).write_bytes(name.encode())
    atomic_json(path / 'state.json', state)


def test_atomic_checkpoint_reconciles_missing_report_publication(tmp_path):
    settings = config()
    warmup_file = tmp_path / 'warmup-games.json'
    pin_json(warmup_file, [])
    warmup = dict(games_file=str(warmup_file), games_sha256=sha256(warmup_file))
    root = tmp_path / 'checkpoints'
    fake_checkpoint(root / 'round-0000', dict(round=0, config=settings, warmup=warmup))
    games = tmp_path / 'games.json'; schedule = tmp_path / 'schedule.json'
    pin_json(games, []); pin_json(schedule, [])
    result = dict(round=1, games_file=str(games), games_sha256=sha256(games),
                  schedule_file=str(schedule), schedule_sha256=sha256(schedule),
                  handoff_directory=str(tmp_path / 'handoffs'), handoff_hashes={})
    fake_checkpoint(root / 'round-0001', dict(round=1, config=settings, round_result=result))
    report = dict(checkpoints={'0': hashes(root / 'round-0000')}, rounds=[])
    assert restore_report(report, root, settings) == 1
    assert report['rounds'] == [result] and report['completed_games'] == 1000
    assert report['checkpoints']['1'] == hashes(root / 'round-0001')
    (root / 'round-0001/optimizer.npz').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='changed'):
        restore_report(report, root, settings)


def test_cleanup_preserves_receipts_current_and_previous_rounds(tmp_path):
    for number in range(1, 5):
        directory = tmp_path / f'round-{number:04d}'
        (directory / 'trajectories').mkdir(parents=True)
        (directory / 'trajectories/sample').write_bytes(b'rollout')
        pin_json(directory / 'committed.json', dict(round=number))
        pin_json(directory / 'schedule.json', [])
        pin_json(directory / 'handoffs/game-1.json', {})
    assert cleanup_own_trajectories(tmp_path, 4) == [1, 2]
    for number in range(1, 5):
        directory = tmp_path / f'round-{number:04d}'
        assert (directory / 'schedule.json').exists()
        assert (directory / 'handoffs/game-1.json').exists()
        assert (directory / 'trajectories').exists() is (number >= 3)
