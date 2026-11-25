"""Temporal credit, stored rollout admission, and native PPO packing."""

import numpy as np
import pytest

from patchwork_automaton.neural.advantages import terminal_gae
from patchwork_automaton.replay.intermediate_credit import intermediate_targets


@pytest.mark.parametrize('outcome', [-1., 0., 1.])
def test_terminal_settlement_and_control(outcome):
    values = [.1, .4, -.25]
    potentials = [0., .15, -.08]
    returns, advantages = intermediate_targets(values, potentials, [2, 7, 12], outcome,
                                              arm='archetype', lam=1.)
    np.testing.assert_allclose(returns, outcome - np.array(potentials), atol=1e-7)
    np.testing.assert_allclose(advantages, returns - values, atol=1e-7)
    assert returns[0] == outcome
    control, advantage = intermediate_targets(values, [0., 0., 0.], [2, 7, 12], outcome,
                                              arm='control', lam=.95)
    np.testing.assert_array_equal(control, np.full(3, outcome))
    np.testing.assert_allclose(advantage, terminal_gae(values, outcome, lam=.95), atol=1e-7)


def test_factors_do_not_decay_time_or_duplicate_progress():
    returns, advantages = intermediate_targets([.2, -.1, .3, 0.], [0., .1, .1, -.05],
                                              [11, 14, 14, 18], 1., arm='archetype', lam=.95)
    np.testing.assert_allclose(returns, [1., .9, .9, 1.05], atol=1e-7)
    np.testing.assert_allclose(advantages, [.700125, .9475, .5475, 1.05], atol=1e-6)


@pytest.mark.parametrize('potentials,revisions,arm', [
    ([.01, .01], [1, 2], 'archetype'),
    ([0., np.nan], [1, 2], 'archetype'),
    ([0., .21], [1, 2], 'archetype'),
    ([0., .01], [1, 1], 'archetype'),
    ([0., .01], [2, 1], 'archetype'),
    ([0., .01], [1, 2], 'control'),
    ([[0.], [.01]], [1, 2], 'archetype'),
])
def test_invalid_temporal_metadata(potentials, revisions, arm):
    with pytest.raises(ValueError):
        intermediate_targets([0., 0.], potentials, revisions, 1., arm=arm, lam=.95)


def test_native_packing_and_critic_targets(tmp_path):
    tf = pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.experiment import make_trainer
    from patchwork_automaton.neural.ppo import normalized_advantages
    from patchwork_automaton.neural.rollout_records import Sample, TrajectoryWriter
    from patchwork_automaton.replay.arena_hartford_native import Projector
    from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog, VERSION
    from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic

    model = HartfordNativeActorCritic(catalog([]))
    trainer = make_trainer(model, dict(algorithm='ppo', architecture=VERSION, policy_temperature=.5,
                                       learning_rate=.0001, train_batch=2, advantage_estimator='gae',
                                       intermediate_rewards='archetype'))
    encoder = NativeEncoder(model.native_cards)
    prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
        dict(attackerInstanceId=10, legalDamageRecipients=[dict(playerSystemSeatId=2)])]))
    response_type = 'ClientMessageType_SubmitAttackersReq'
    response = dict(index=0, seat=1, response_type=response_type, response=dict(type=response_type))
    record = Projector({}).convert(response, {}, prompt).decisions[0].encode(encoder)
    probabilities = np.full(len(record.roles), -np.log(len(record.roles)), np.float32)
    games = []
    for index, outcome in enumerate((1., -1.)):
        writer = TrajectoryWriter(tmp_path / f'game-{index}.pkl.gz')
        for revision, potential in ((4, 0.), (7, .125), (7, .125)):
            arrays = dict(_compact=record, candidate_mask=np.ones(len(record.roles), bool),
                          _reward_potential=potential, _reward_revision=revision)
            writer.write(Sample(arrays, np.zeros(0, np.float32), True, 0, 0., probabilities))
        writer.close()
        deck = 'izzet-prowess'
        games.append(dict(game_id=index, path=writer.path, samples=3, reward=outcome, deck=deck,
                          intermediate_rewards=dict(arm='archetype', samples=3, deck=deck),
                          policy_temperature=.5))

    # Warmup/evaluation, resident update and two-pass fallback use the same targets.
    expected = np.array([1., .875, .875, -1., -1.125, -1.125])
    evaluated = trainer._load_files(games)
    resident = trainer._load_files(games, for_update=True)
    fallback = trainer._pack_update_files(games, progress=None)
    for actual in (evaluated.returns, resident.returns, fallback[2]):
        np.testing.assert_array_equal(actual, expected)
    raw = np.array([.125 + .95 * .875, .875, .875, .125 - .95 * 1.125, -1.125, -1.125])
    expected_adv = normalized_advantages(raw, 0., np.ones(6, bool), trainer.advantage_scale_floor)
    np.testing.assert_allclose(resident.advantages, expected_adv)
    np.testing.assert_array_equal(resident.advantages, fallback[5])
    np.testing.assert_array_equal(resident.store.data['returns'].numpy(), evaluated.returns)
    with pytest.raises(ValueError, match='receipt'):
        trainer._load_files([dict(games[0], intermediate_rewards=dict(arm='control', samples=3, deck=deck))])
    tf.keras.backend.clear_session()
