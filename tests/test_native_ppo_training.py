"""Native-v4 PPO distribution, whole-game validation and restart checks."""
from copy import deepcopy
from pathlib import Path
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')

import numpy as np
import pytest

tf = pytest.importorskip('tensorflow')
import keras

from patchwork_automaton.neural.batching import record_batch
from patchwork_automaton.neural.experiment import make_trainer, save_checkpoint, load_checkpoint
from patchwork_automaton.neural.inference_processes import weights_digest
from patchwork_automaton.neural.rollout_records import Sample, TrajectoryWriter
from patchwork_automaton.neural.standard_policy import StandardPolicy
from patchwork_automaton.replay.arena_hartford_native import Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog, VERSION
from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic
from patchwork_automaton.replay.hartford_native_ppo import NativePPOTrainer


def config(**changes):
    return dict(algorithm='ppo', architecture=VERSION, policy_temperature=0.5,
                learning_rate=1e-4, value_learning_rate=0.001, train_batch=2,
                ppo_epochs=1, ppo_clip=0.2, target_kl=0.02, max_state_kl=0.5,
                entropy_weight=0., seed=901, concurrent_updates=False,
                value_max_steps=2, compact_input_mib=128, **changes)


@pytest.fixture
def model():
    keras.utils.set_random_seed(29)
    result = HartfordNativeActorCritic(catalog([]))
    result(result.example_inputs())
    yield result
    keras.backend.clear_session()


def sample(model, *, action=0, attackers=2):
    prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
        dict(attackerInstanceId=10+i, legalDamageRecipients=[dict(playerSystemSeatId=2)])
        for i in range(attackers)]))
    response = dict(index=0, seat=1, response_type='ClientMessageType_SubmitAttackersReq',
                    response=dict(type='ClientMessageType_SubmitAttackersReq'))
    record = Projector({}).convert(response, {}, prompt).decisions[0].encode(NativeEncoder(model.native_cards))
    item = Sample(dict(_compact=record, candidate_mask=np.ones(len(record.roles), bool)),
                  np.zeros(0, np.float32), True, action, 0., None)
    batch = record_batch(model, [item])
    output = model(batch, training=False)
    item.value = float(output['value'][0, 0])
    item.log_probs = tf.nn.log_softmax(output['logits'] / 0.5).numpy()[0]
    return item


def trajectories(root, model, rewards=(1., -1.), *, first_id=100):
    rows = []
    for index, reward in enumerate(rewards):
        writer = TrajectoryWriter(Path(root) / f'game-{first_id+index}.pkl.gz')
        for action in (0, 1):
            writer.write(sample(model, action=action, attackers=2+index))
        writer.close()
        rows.append(dict(path=str(writer.path), samples=2, reward=reward,
                         game_id=first_id+index, policy_temperature=0.5))
    return rows


def test_temperature_half_ratios_kl_entropy_and_gradient(model):
    trainer = make_trainer(model, config())
    assert isinstance(trainer, NativePPOTrainer)
    item = sample(model)
    batch = record_batch(model, [item])
    actions = tf.constant([item.action], tf.int32)
    returns = tf.constant([1.], tf.float32)
    old = tf.constant(item.log_probs[None], tf.float32)
    chosen = tf.constant([item.log_probs[item.action]], tf.float32)
    advantages = tf.constant([1.], tf.float32)
    before = trainer._state()
    metrics = trainer.measure(batch, actions, returns, chosen, advantages).numpy()
    np.testing.assert_allclose(metrics[1], -1., atol=1e-7)
    np.testing.assert_allclose(metrics[4:], [0., 0.], atol=1e-7)
    expected_entropy = -(np.exp(item.log_probs)*item.log_probs).sum()
    np.testing.assert_allclose(metrics[3], expected_entropy, atol=1e-6)
    np.testing.assert_allclose(trainer.drift(batch, old), [0., 0.], atol=1e-7)
    for fn in (trainer.measure_with_drift, trainer.measure_actor_with_drift):
        _, drift = fn(batch, actions, returns, chosen, advantages, old)
        np.testing.assert_allclose(drift, [0., 0.], atol=1e-7)
    kl, choices, p_old, p_new = trainer.actor_state_drift(batch, old, actions)
    np.testing.assert_allclose(kl, [0.], atol=1e-7)
    np.testing.assert_array_equal(choices, [True])
    np.testing.assert_allclose(p_old, p_new, atol=1e-7)
    assert trainer._state() == before

    with tf.GradientTape() as tape:
        ppo_loss = trainer._terms(batch, actions, returns, chosen, advantages)[1]
    ppo_gradients = tape.gradient(ppo_loss, model.actor.trainable_variables)
    with tf.GradientTape() as tape:
        raw = model.actor_output(batch, training=True)['logits']
        expected = -tf.reduce_mean(tf.gather(tf.nn.log_softmax(raw/0.5), actions, axis=1, batch_dims=1))
    ce_gradients = tape.gradient(expected, model.actor.trainable_variables)
    for actual, reference in zip(ppo_gradients, ce_gradients, strict=True):
        if actual is None or reference is None:
            assert actual is None and reference is None
        else:
            np.testing.assert_allclose(tf.convert_to_tensor(actual), tf.convert_to_tensor(reference), rtol=1e-5, atol=1e-7)
    trainer.step(batch, actions, returns, chosen, advantages)
    updated = tf.nn.log_softmax(model.actor_output(batch)['logits']/0.5).numpy()[0, item.action]
    assert updated > item.log_probs[item.action]


def test_warmup_is_critic_only_and_validation_is_readonly(tmp_path, model, monkeypatch):
    monkeypatch.setattr('patchwork_automaton.replay.hartford_native_ppo.CHUNK_SAMPLES', 2)
    trainer = make_trainer(model, config())
    train = trajectories(tmp_path, model, (1., 1.))
    validation = trajectories(tmp_path, model, (1.,), first_id=500)
    before_actor = weights_digest(model.actor.get_weights())
    before_optimizer = weights_digest([np.asarray(v) for v in trainer.optimizer.variables])
    before_rng = deepcopy(trainer.rng.bit_generator.state)
    report = trainer.warmup_critic(train, validation, epochs=3, seed=11, batch_size=2)
    assert report['best_epoch'] > 0
    assert report['selected_validation']['value']['mse'] < report['initial_validation']['value']['mse']
    assert report['training_games'] == 2 and report['validation_games'] == 1
    assert weights_digest(model.actor.get_weights()) == before_actor
    assert weights_digest([np.asarray(v) for v in trainer.optimizer.variables]) == before_optimizer
    assert trainer.rng.bit_generator.state == before_rng
    before = trainer._state()
    measured = trainer.evaluate_files(validation)
    assert measured['training_state_unchanged'] and trainer._state() == before
    with pytest.raises(ValueError, match='overlap whole games'):
        trainer.warmup_critic(train, [dict(validation[0], game_id=train[0]['game_id'])])
    assert trainer._state() == before


def test_chunked_diagnostics_preserve_global_moments(tmp_path, model, monkeypatch):
    trainer = make_trainer(model, config())
    rows = trajectories(tmp_path, model, rewards=(1., -1., 0.))
    full = trainer._measure_files(trainer._load_files(rows))
    monkeypatch.setattr('patchwork_automaton.replay.hartford_native_ppo.CHUNK_SAMPLES', 2)
    chunked = trainer.evaluate_files(rows)
    assert chunked['chunks'] == 3 and chunked['samples'] == full['samples']
    assert chunked['games'] == full['games'] == 3
    for key in ('mean_policy_kl', 'entropy', 'max_probability_error', 'max_behavior_value_error'):
        np.testing.assert_allclose(chunked[key], full[key], atol=1e-7)
    for group in ('value', 'behavior_value'):
        for key, value in full[group].items():
            np.testing.assert_allclose(chunked[group][key], value, atol=1e-7)


def test_native_ppo_update_and_exact_checkpoint_restart(tmp_path, model):
    settings = config()
    trainer = make_trainer(model, settings)
    initial = trajectories(tmp_path, model)
    result = trainer.update_files(initial)
    assert result['accepted_steps'] == 2 and result['policy_temperature'] == 0.5
    assert result['behavior_admission']['max_state_kl'] < 1e-6
    before = trainer._state()
    save_checkpoint(tmp_path/'checkpoints', model, trainer, dict(round=1, config=settings), policy_type=StandardPolicy)
    restored_model, restored, state = load_checkpoint(tmp_path/'checkpoints', policy_type=StandardPolicy)
    assert isinstance(restored, NativePPOTrainer)
    assert restored.policy_temperature == 0.5
    assert restored._state() == before
    current = trajectories(tmp_path, model, first_id=800)
    left = trainer.update_files(current)
    right = restored.update_files(current)
    assert left['accepted_steps'] == right['accepted_steps']
    assert trainer._state() == restored._state()


def test_bad_temperature_and_nonterminal_records_fail_before_mutation(tmp_path, model):
    trainer = make_trainer(model, config())
    rows = trajectories(tmp_path, model)
    before = trainer._state()
    with pytest.raises(ValueError, match='temperature differs'):
        trainer.update_files([dict(rows[0], policy_temperature=1.0)])
    with pytest.raises(ValueError, match='genuine terminal'):
        trainer.update_files([dict(rows[0], adjudicated=True)])
    assert trainer._state() == before
    # A critic-only change also invalidates frozen advantage predictions.
    original_critic = model.critic.get_weights()
    model.critic.value_head.layers[-1].bias.assign_add(tf.ones_like(model.critic.value_head.layers[-1].bias))
    changed_critic = trainer._state()
    with pytest.raises(ValueError, match='values do not match'):
        trainer.update_files(rows)
    assert trainer._state() == changed_critic
    model.critic.set_weights(original_critic)
    # A correctly normalized distribution from another actor is still stale.
    model.actor.score.bias.assign_add(tf.ones_like(model.actor.score.bias))
    model.actor.score.kernel.assign_add(tf.ones_like(model.actor.score.kernel))
    changed = trainer._state()
    with pytest.raises(ValueError, match='behavior does not match'):
        trainer.update_files(rows)
    assert trainer._state() == changed
    missing_temperature = config()
    del missing_temperature['policy_temperature']
    with pytest.raises(ValueError, match='explicit sampling temperature'):
        make_trainer(model, missing_temperature)
