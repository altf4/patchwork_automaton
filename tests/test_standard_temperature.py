"""Temperature reaches gameplay workers, ordinary choices, and numeric factors."""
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
from patchwork_automaton.hartford.hartford_native_features import NativeEncoder, VERSION, catalog


def position():
    fixture = json.loads((Path(__file__).parent / 'fixtures/hartford-native-combat.json').read_text())
    raw = deepcopy(next(row for row in fixture['positions'] if row['decision'] == 'attackers'))
    match = SimpleNamespace(session='temperature', handle=Handle('rustmage', 'game', 'temperature'),
                            _raw=lambda _: raw)
    return learning_observation(match, raw['actor'])


class Scores:
    def __init__(self):
        self.logits = []

    def predict(self, batch, **kwargs):
        count = len(batch['_compact'].roles)
        logits = np.arange(count, dtype=np.float32) * .6
        self.logits.append(logits.astype(np.float64))
        return dict(logits=logits[None], value=np.zeros((1, 1), np.float32),
                    memory_out=np.zeros((1, 0), np.float32))


class ProbabilityCapture:
    def __init__(self):
        self.probabilities = []

    def choice(self, count, *, p):
        self.probabilities.append(p.copy())
        return int(np.searchsorted(np.cumsum(p), .73))


def policy(**options):
    encoder = NativeEncoder(catalog([]))
    model = SimpleNamespace(input_format=VERSION, native_cards=encoder.cards,
                            feature_spec=encoder.feature_spec, memory_size=0)
    batcher = Scores()
    return StandardInferencePolicy(model, batcher=batcher, **options), batcher


@pytest.mark.parametrize('temperature', [1., .5])
def test_worker_ordinary_temperature_controls_probabilities_and_recorded_log_probs(temperature):
    samples = []
    actor, batcher = policy(temperature=temperature, sink=SimpleNamespace(write=samples.append))
    actor.rng = ProbabilityCapture()
    obs = position()
    response = actor.act(obs).response
    logits = batcher.logits[0] / temperature
    expected = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(actor.rng.probabilities[0], expected, rtol=1e-14)
    np.testing.assert_allclose(samples[0].log_probs, np.log(expected), rtol=1e-6)
    index = int(np.searchsorted(np.cumsum(expected), .73))
    assert samples[0].action == index
    assert response == actor.encoder.expand_options(obs.decision)[index][0]


@pytest.mark.parametrize('temperature', [1., .5])
def test_worker_large_numeric_choices_apply_temperature_to_every_factor(temperature):
    actor, batcher = policy(temperature=temperature)
    actor.rng = ProbabilityCapture()
    obs = position()
    option = Option('domain:x_choice', 'domain', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
    decision = replace(obs.decision, kind='x', options=(option,))
    obs = obs._replace(decision=decision, native=dict(obs.native, decision='x'))
    response = actor.act(obs).response
    assert response.option == 'domain:x_choice'
    assert len(batcher.logits) == len(actor.rng.probabilities) == 3
    digits = []
    for logits, actual in zip(batcher.logits, actor.rng.probabilities, strict=True):
        expected = np.exp(logits / temperature) / np.exp(logits / temperature).sum()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)
        digits.append(int(np.searchsorted(np.cumsum(expected), .73)))
    assert response.value == 100 * digits[0] + 10 * digits[1] + digits[2]


@pytest.mark.parametrize('factored', [False, True])
def test_default_and_explicit_unit_temperature_preserve_original_rng_sequence(factored):
    obs = position()
    if factored:
        option = Option('domain:x_choice', 'domain', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
        obs = obs._replace(decision=replace(obs.decision, kind='x', options=(option,)),
                           native=dict(obs.native, decision='x'))
    for seed in range(10):
        default, batcher = policy(seed=seed)
        explicit, _ = policy(seed=seed, temperature=1.)
        response = default.act(obs).response
        assert explicit.act(obs).response == response
        rng = np.random.default_rng(seed)
        indices = []
        for logits in batcher.logits:
            if factored:
                probabilities = np.exp(logits - logits.max())
                probabilities /= probabilities.sum()
            else:
                logp = logits - np.max(logits)
                logp -= np.log(np.exp(logp).sum())
                probabilities = np.exp(logp)
            indices.append(int(rng.choice(len(logits), p=probabilities)))
        if factored:
            assert response.value == 100 * indices[0] + 10 * indices[1] + indices[2]
        else:
            assert response == default.encoder.expand_options(obs.decision)[indices[0]][0]


@pytest.mark.parametrize('temperature', [1., .5])
@pytest.mark.parametrize('factored', [False, True])
def test_greedy_uses_argmax_without_drawing_random_numbers(temperature, factored):
    actor, batcher = policy(temperature=temperature, greedy=True)
    actor.rng = ProbabilityCapture()
    obs = position()
    if factored:
        option = Option('domain:x_choice', 'domain', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
        obs = obs._replace(decision=replace(obs.decision, kind='x', options=(option,)),
                           native=dict(obs.native, decision='x'))
    response = actor.act(obs).response
    if factored:
        assert response.value == 999
        assert len(batcher.logits) == 3
    else:
        assert response == actor.encoder.expand_options(obs.decision)[int(np.argmax(batcher.logits[0]))][0]
    assert actor.rng.probabilities == []


@pytest.mark.parametrize('temperature', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_temperatures_fail_before_model_or_engine_access(temperature):
    from patchwork_automaton.rl.standard_direct import play
    from patchwork_automaton.rl.standard_imitation import _play_standard_game_python
    with pytest.raises(ValueError, match='Temperature'):
        StandardInferencePolicy(None, batcher=None, temperature=temperature)
    for run in (play, _play_standard_game_python):
        with pytest.raises(ValueError, match='Temperature'):
            run({}, temperature=temperature)


def test_python_playback_forwards_temperature_to_learner(monkeypatch):
    from patchwork_automaton.rl.standard_imitation import _play_standard_game_python
    seen = []

    def capture(model, **kwargs):
        seen.append(kwargs)
        raise RuntimeError('stop after policy construction')

    monkeypatch.setattr('patchwork_automaton.neural.standard_inference.StandardInferencePolicy', capture)
    row = _play_standard_game_python(dict(seed=7, index=0, decks=['a', 'b']),
                                     learner_seat=0, model=object(), temperature=.5)
    assert row['status'] == 'error' and 'stop after policy construction' in row['error']
    assert len(seen) == 1 and seen[0]['temperature'] == .5
    assert seen[0]['seed'] == 14


@pytest.mark.parametrize('temperature', [1., .5])
def test_direct_playback_scales_selection_and_recorded_probabilities(monkeypatch, tmp_path, temperature):
    from patchwork_automaton.rl import standard_direct as direct
    from patchwork_automaton.neural.standard_features import StandardEncoder
    from patchwork_automaton.neural.rollout_records import read_trajectory

    class Engine:
        chosen = None
        def ds_new(self, config): return 1
        def ds_observe(self, handle, player): return player
        def ds_metadata(self, view, pointer):
            pointer._obj.actor = 0
            pointer._obj.turn = 1
            pointer._obj.outcome = -1 if self.chosen is None else 0
            return True
        def ds_prepare(self, view, concede, pointer): pointer._obj.value = 2; return True
        def ds_encode(self, view):
            return dict(candidate_mask=np.ones(2, bool), candidates=np.zeros((2, 1), np.float32))
        def ds_history_take(self, handle, view): return {}
        def ds_history_observe(self, handle, view): return True
        def ds_choice_kind(self, view, index): return 'Pass'
        def ds_apply_choice(self, handle, view, index): self.chosen = index; return True
        def ds_view_free(self, view): pass
        def ds_free(self, handle): pass

    engine = Engine()
    rng = ProbabilityCapture()
    monkeypatch.setattr(direct, 'library', lambda: engine)
    monkeypatch.setattr(direct, 'check', lambda lib, result: result)
    monkeypatch.setattr(direct, 'arrays', lambda lib, result: result)
    monkeypatch.setattr(direct, 'string', lambda lib, result: result)
    monkeypatch.setattr(direct, 'standard_deck', lambda *a, **k: SimpleNamespace(cards=[]))
    monkeypatch.setattr(direct.np.random, 'default_rng', lambda seed: rng)
    scores = np.array([[0., .6]], np.float32)
    batcher = SimpleNamespace(predict=lambda *a, **k: dict(logits=scores, value=np.zeros((1, 1)),
                                                        memory_out=np.zeros((1, 0))))
    model = SimpleNamespace(feature_spec=StandardEncoder.feature_spec, memory_size=0)
    row = direct.play(dict(seed=7, index=0, decks=['a', 'b'], starting_player='P0'),
                      model=model, batcher=batcher, learner_seat=0, output=tmp_path,
                      record_ppo=True, temperature=temperature,
                      opponent_policy_factory=lambda deck: SimpleNamespace())
    assert row['status'] == 'win', row.get('error')
    expected = np.exp(scores[0].astype(np.float64) / temperature)
    expected /= expected.sum()
    np.testing.assert_allclose(rng.probabilities[0], expected, rtol=1e-14)
    sample = next(read_trajectory(row['trajectories'][0]['path']))
    np.testing.assert_allclose(sample.log_probs, np.log(expected), rtol=1e-6)
    assert sample.action == engine.chosen == int(np.searchsorted(np.cumsum(expected), .73))
