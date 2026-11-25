import numpy as np
import pytest

from examples.evaluate_intermediate_rewards import reserved_schedule
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.neural.rollout_records import Sample, read_trajectory
from patchwork_automaton.replay import intermediate_rewards as shaping
from patchwork_automaton.replay.native_ppo_experiment import INTERMEDIATE_PROTOCOL, planned


def test_writer_attaches_training_only_potential_per_decision(tmp_path, monkeypatch):
    from patchwork_automaton.replay import reward_combat
    monkeypatch.setattr(reward_combat, 'combat_potential', lambda deck, raw: raw['test_score'])
    sample = Sample({'input': 2}, np.empty(0), True, 0, .25, np.zeros(1))
    writer = shaping.IntermediateTrajectoryWriter(tmp_path/'game.gz', 'four-color-control', 1, 'archetype')
    for revision, score in [(0, 1.), (3, .25), (7, .5)]:
        writer.observe_frame(dict(viewer='P1', actor='P1', revision=revision, test_score=score))
        writer.write(sample)
        writer.write(sample)
    writer.close()
    rows = list(read_trajectory(writer.path))
    assert [r.arrays['_reward_revision'] for r in rows] == [0, 0, 3, 3, 7, 7]
    assert [r.arrays['_reward_potential'] for r in rows] == pytest.approx([0, 0, -.15, -.15, -.1, -.1])
    assert sample.arrays == {'input': 2}
    assert writer.diagnostics()['changes'] == 2


def test_control_only_records_zero_and_rejects_other_seats(tmp_path):
    writer = shaping.IntermediateTrajectoryWriter(tmp_path/'game.gz', 'jund-sacrifice', 0, 'control')
    with pytest.raises(ValueError, match='another seat'):
        writer.observe_frame(dict(viewer='P1'))
    writer.observe_frame(dict(viewer='P0', actor='P1', revision=8))
    sample = Sample({}, np.empty(0), True, 0, 0., np.zeros(1))
    with pytest.raises(ValueError, match='learner'):
        writer.write(sample)
    writer.observe_frame(dict(viewer='P0', actor='P0', revision=9))
    writer.write(sample)
    writer.close()
    assert next(read_trajectory(writer.path)).arrays['_reward_potential'] == 0.


def test_paired_schedule_covers_ten_decks_and_reserves_evaluation():
    config = dict(protocol=INTERMEDIATE_PROTOCOL, seed=42, rounds=50, holdout_rounds=45,
                  warmup_games=0, smoke=False)
    control = planned(dict(config, intermediate_rewards='control'), 1)
    shaped = planned(dict(config, intermediate_rewards='archetype'), 1)
    for left, right in zip(control, shaped, strict=True):
        if left['partition'] == 'training':
            assert left.pop('intermediate_rewards') == 'control'
            assert right.pop('intermediate_rewards') == 'archetype'
        assert left == right
        assert 'intermediate_rewards' not in left
    assert set(shaping.DECK_ARCHETYPES) == set(HARTFORD_DECKS) == {r['learner_deck'] for r in shaped}
    reserved = reserved_schedule(42, 10, 'focal', 'parent')
    training_seeds = {row['seed'] for r in range(46, 51)
                      for row in planned(dict(config, intermediate_rewards='control'), r)}
    assert not training_seeds.intersection(row['seed'] for row in reserved)
    assert all('intermediate_rewards' not in row for row in reserved)
