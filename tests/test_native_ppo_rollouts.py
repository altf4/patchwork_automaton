"""Native PPO retains every sampled factor and the actual behavior measure."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.core import Handle, Option
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
from patchwork_automaton.hartford.hartford_native_features import NativeDecision, NativeEncoder, VERSION, catalog


def position(*options):
    fixture = json.loads((Path(__file__).parent / 'fixtures/hartford-native-combat.json').read_text())
    raw = deepcopy(next(row for row in fixture['positions'] if row['decision'] == 'attackers'))
    match = SimpleNamespace(session='native-ppo', handle=Handle('rustmage', 'game', 'native-ppo'),
                            _raw=lambda _: raw)
    obs = learning_observation(match, raw['actor'])
    if options:
        obs = obs._replace(decision=replace(obs.decision, kind='x', options=options),
                           native=dict(obs.native, decision='x'))
    return obs


class Scores:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def predict(self, batch, **kwargs):
        count = len(batch['_compact'].roles)
        logits = np.arange(count, dtype=np.float32) * .3
        value = float(len(self.calls)) / 10
        self.calls.append((batch, kwargs, logits.copy(), value))
        if len(self.calls) == self.fail_on:
            value = float('nan')
        return dict(logits=logits[None], value=np.array([[value]], np.float32),
                    memory_out=np.zeros((1, 0), np.float32))


class LastChoice:
    def choice(self, count, *, p):
        assert np.isclose(p.sum(), 1.)
        return count - 1


def policy(*, sink=None, seed=42, batcher=None, temperature=.5):
    encoder = NativeEncoder(catalog([]))
    model = SimpleNamespace(input_format=VERSION, native_cards=encoder.cards,
                            feature_spec=encoder.feature_spec, memory_size=0, card_count=1)
    batcher = batcher or Scores()
    return StandardInferencePolicy(model, batcher=batcher, temperature=temperature,
                                   version=7, seed=seed, sink=sink), batcher


def assert_records(samples, calls, temperature):
    assert len(samples) == len(calls) > 0
    for sample, (batch, metadata, logits, value) in zip(samples, calls, strict=True):
        assert isinstance(sample.arrays['_compact'], NativeDecision)
        assert sample.arrays['_compact'] is batch['_compact']
        assert sample.arrays['candidate_mask'].all()
        assert metadata['version'] == 7 and metadata['unbatched'] is True
        assert sample.advance is True and sample.memory.shape == (0,)
        assert np.isclose(sample.value, value)
        scaled = logits.astype(np.float64) / temperature
        logp = scaled - scaled.max()
        logp -= np.log(np.exp(logp).sum())
        np.testing.assert_allclose(sample.log_probs, logp, atol=1e-6)
        assert 0 <= sample.action < len(logp)
        np.testing.assert_allclose(np.exp(sample.log_probs).sum(), 1., atol=1e-6)


@pytest.mark.parametrize('temperature', [1., .5])
def test_each_numeric_digit_has_its_own_native_record_value_and_behavior_distribution(temperature):
    samples = []
    actor, batcher = policy(sink=SimpleNamespace(write=samples.append), temperature=temperature)
    actor.rng = LastChoice()
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=7, maximum=1006)]))
    response = actor.act(position(option)).response
    assert response.option == 'domain:x_choice' and response.value == 1006
    assert len(samples) == 3
    assert_records(samples, batcher.calls, temperature)
    assert [sample.action for sample in samples] == [9, 9, 9]
    # The second and third digit retain different known causal prefixes.
    assert not np.array_equal(samples[1].arrays['_compact'].context[2],
                              samples[2].arrays['_compact'].context[2])


def test_forced_numeric_suffixes_do_not_create_fake_policy_samples():
    samples = []
    actor, batcher = policy(sink=SimpleNamespace(write=samples.append))
    actor.rng = LastChoice()
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=0, maximum=1000)]))
    assert actor.act(position(option)).response.value == 1000
    assert len(samples) == len(batcher.calls) == 1
    assert len(samples[0].log_probs) == 2


def test_root_and_interval_choices_are_recorded_alongside_sampled_digits():
    samples = []
    actor, batcher = policy(sink=SimpleNamespace(write=samples.append))
    actor.rng = LastChoice()
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[
        dict(minimum=0, maximum=20), dict(minimum=100, maximum=1099)]))
    finite = Option('action:0', 'finite', 'Pass', dict(action=dict(kind='Pass')))
    assert actor.act(position(finite, option)).response.value == 1099
    assert len(samples) == 5  # choose domain, interval, then three digits
    assert_records(samples, batcher.calls, .5)


def test_large_payment_records_all_nonforced_color_allocations():
    from patchwork_automaton.backends.rustmage import domain_action
    samples = []
    actor, batcher = policy(sink=SimpleNamespace(write=samples.append))
    actor.rng = LastChoice()
    option = Option('domain:mana_payment', 'mana_payment', 'Pay',
                    dict(required=[0] * 6, available=[5] * 6, generic=15))
    response = actor.act(position(option)).response
    assert response.value == (5, 5, 5, 0, 0, 0)
    assert domain_action(option, response.value)['payment'] == list(response.value)
    assert len(samples) == 3
    assert_records(samples, batcher.calls, .5)


@pytest.mark.parametrize('seed', [0, 1, 42, 43, 44])
def test_recording_factors_preserves_the_existing_sampling_sequence(seed):
    samples = []
    recorded, _ = policy(sink=SimpleNamespace(write=samples.append), seed=seed)
    reference, _ = policy(seed=seed)
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
    obs = position(option)
    assert recorded.act(obs).response == reference.act(obs).response
    assert len(samples) == 3
    assert recorded.rng.bit_generator.state == reference.rng.bit_generator.state


def test_failed_later_factor_does_not_publish_an_incomplete_response():
    samples = []
    actor, batcher = policy(sink=SimpleNamespace(write=samples.append), batcher=Scores(fail_on=2))
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
    with pytest.raises(ValueError, match='Nonfinite behavior value'):
        actor.act(position(option))
    assert len(batcher.calls) == 2 and samples == [] and actor.previous == {}


def test_native_factor_records_round_trip_without_losing_provenance(tmp_path):
    from patchwork_automaton.neural.rollout_records import TrajectoryWriter, read_trajectory
    from patchwork_automaton.hartford.hartford_native_features import pack
    writer = TrajectoryWriter(tmp_path / 'choices.pkl.gz')
    actor, _ = policy(sink=writer)
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
    actor.act(position(option))
    writer.close()
    samples = list(read_trajectory(writer.path))
    assert writer.count == len(samples) == 3
    arrays = pack([sample.arrays['_compact'] for sample in samples])
    assert len(arrays['action']) == 3
    for key in ('source_ability_group', 'source_ability_unique'):
        assert arrays[key].shape == (30,) and arrays[key].dtype == np.int64


def test_greedy_behavior_cannot_be_mislabeled_as_sampled_ppo():
    with pytest.raises(ValueError, match='PPO trajectories require sampled'):
        StandardInferencePolicy(None, batcher=None, greedy=True, sink=object())


def test_selfplay_worker_metadata_preserves_each_models_own_encoder(monkeypatch):
    from patchwork_automaton.rl import standard_selfplay_processes as processes
    from patchwork_automaton.neural.compact_identity import IdentityEncoder, VERSION as IDENTITY
    metadata = []
    monkeypatch.setattr(processes, 'InferenceProcessGroup', lambda *args, **kwargs: object())
    monkeypatch.setattr(processes, 'ProcessPoolExecutor',
                        lambda *args, **kwargs: metadata.extend(kwargs['initargs'][2]))
    actor, _ = policy()
    opponent_encoder = IdentityEncoder()
    opponent = SimpleNamespace(input_format=IDENTITY, card_count=1, memory_size=0,
                               feature_spec=opponent_encoder.feature_spec)
    collector = processes.StandardSelfplayCollector(actor.model, opponent, workers=1)
    try:
        assert metadata[0]['native_cards'] == list(actor.model.native_cards)
        assert 'native_cards' not in metadata[1]
        learner = StandardInferencePolicy(SimpleNamespace(**metadata[0]), batcher=Scores())
        historical = StandardInferencePolicy(SimpleNamespace(**metadata[1]), batcher=Scores())
        assert isinstance(learner.encoder, NativeEncoder)
        assert type(historical.encoder) is IdentityEncoder
        assert learner.encoder.manifest()['representation'] == VERSION
        assert historical.encoder.manifest()['representation'] == IDENTITY
    finally:
        for role in collector.connections + collector.worker_connections:
            for connection in role:
                connection.close()
