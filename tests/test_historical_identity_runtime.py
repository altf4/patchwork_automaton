"""Historical opponents retain frozen tensors where the schemas overlap."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.core import Handle, Option
from patchwork_automaton.errors import UnsupportedInteraction
from patchwork_automaton.neural.compact_identity import IdentityEncoder, VERSION as IDENTITY
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
from patchwork_automaton.hartford.historical_identity_runtime import (
    Runtime213IdentityEncoder, VERSION, MAX_CANDIDATES, contract,
)


def position(decision='attackers'):
    fixture = json.loads((Path(__file__).parent / 'fixtures/hartford-native-combat.json').read_text())
    raw = deepcopy(next(row for row in fixture['positions'] if row['decision'] == decision))
    match = SimpleNamespace(session='historical-runtime',
                            handle=Handle('rustmage', 'game', 'historical-runtime'), _raw=lambda _: raw)
    return learning_observation(match, raw['actor'])


def assert_records_equal(left, right):
    assert vars(left).keys() == vars(right).keys()
    for name in vars(left):
        a, b = getattr(left, name), getattr(right, name)
        if isinstance(a, tuple):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize('decision', ['attackers', 'blockers'])
def test_common_state_tensors_and_frozen_manifest_are_exact(decision):
    obs = position(decision)
    raw_before = deepcopy(obs.native)
    old = IdentityEncoder()
    wrapped = Runtime213IdentityEncoder()
    assert old.manifest() == wrapped.manifest()
    old_obs = obs._replace(native=dict(obs.native, schema=198))
    expected = old.encode(old_obs)
    actual = wrapped.encode(obs)
    assert actual.responses == expected.responses
    assert_records_equal(actual.arrays['_compact'], expected.arrays['_compact'])
    assert_records_equal(wrapped.encode(old_obs).arrays['_compact'], expected.arrays['_compact'])
    assert obs.native == raw_before


def test_new_action_projection_preserves_response_and_existing_color_semantics():
    obs = position()
    options = tuple(Option(f'action:{i}', 'finite', color,
                          dict(action=dict(kind='ChooseResolutionColor', color=color)))
                    for i, color in enumerate(('Blue', 'Red')))
    obs = obs._replace(decision=replace(obs.decision, kind='resolution_color', options=options),
                       native=dict(obs.native, decision='resolution_color'))
    wrapped = Runtime213IdentityEncoder()
    choices = wrapped.expand_options(obs.decision)
    actual = wrapped.encode(obs, choices=choices)
    expected_choices = [(response, dict(kind='ChooseMana', production=production))
                        for (response, _), production in zip(choices,
                            ([0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]), strict=True)]
    expected = IdentityEncoder().encode(obs._replace(native=dict(obs.native, schema=198, decision='effect_choice')),
                                        choices=expected_choices)
    assert actual.responses == tuple(response for response, _ in choices)
    assert_records_equal(actual.arrays['_compact'], expected.arrays['_compact'])
    assert actual.arrays['_compact'].input_format == IDENTITY
    assert not hasattr(actual.arrays['_compact'], 'ability_group_ids')


@pytest.mark.parametrize('action', [dict(kind='InventedAction'),
                                  dict(kind='ChooseResolutionColor', color='Blue', undeclared=True),
                                  dict(kind='Pass', undeclared=True)])
def test_unknown_fields_fail_instead_of_being_silently_ignored(action):
    obs = position()
    option = Option('action:1', 'finite', 'unknown', dict(action=action))
    obs = obs._replace(decision=replace(obs.decision, options=(option,)))
    with pytest.raises((ValueError, UnsupportedInteraction)):
        Runtime213IdentityEncoder().encode(obs)


def test_unknown_runtime_schema_is_not_relabelled_as_a_known_schema():
    obs = position()
    with pytest.raises(UnsupportedInteraction, match='does not support schema'):
        Runtime213IdentityEncoder().encode(obs._replace(native=dict(obs.native, schema=214)))


def test_full_numeric_domain_has_no_legacy_256_candidate_prefix():
    obs = position()
    option = Option('domain:x_choice', 'integer', 'X', dict(intervals=[dict(minimum=0, maximum=999)]))
    decision = replace(obs.decision, kind='x', options=(option,))
    choices = Runtime213IdentityEncoder().expand_options(decision)
    assert len(choices) == 1000
    assert {response.value for response, _ in choices} == set(range(1000))
    too_many = replace(option, constraints=dict(intervals=[dict(minimum=0, maximum=MAX_CANDIDATES)]))
    with pytest.raises(UnsupportedInteraction, match='no validated numeric-factor context'):
        Runtime213IdentityEncoder().expand_options(replace(decision, options=(too_many,)))


def test_worker_requires_explicit_projection_marker_and_receipt_describes_loss():
    old = IdentityEncoder()
    model = SimpleNamespace(input_format=IDENTITY, feature_spec=old.feature_spec, memory_size=0,
                            historical_runtime_projection=VERSION)
    actor = StandardInferencePolicy(model, batcher=None)
    assert type(actor.encoder) is Runtime213IdentityEncoder
    assert contract()['version'] == VERSION
    assert contract()['weights_and_vocabulary_unchanged'] is True
    assert contract()['limitations']
    model.historical_runtime_projection = 'unrecognized'
    with pytest.raises(ValueError, match='Unknown historical identity runtime projection'):
        StandardInferencePolicy(model, batcher=None)


def test_projection_marker_reaches_only_the_marked_selfplay_worker(monkeypatch):
    from patchwork_automaton.rl import standard_selfplay_processes as processes
    metadata = []
    monkeypatch.setattr(processes, 'InferenceProcessGroup', lambda *args, **kwargs: object())
    monkeypatch.setattr(processes, 'ProcessPoolExecutor',
                        lambda *args, **kwargs: metadata.extend(kwargs['initargs'][2]))
    old = IdentityEncoder()
    learner = SimpleNamespace(input_format=IDENTITY, card_count=1, memory_size=0, feature_spec=old.feature_spec)
    opponent = SimpleNamespace(**vars(learner), historical_runtime_projection=VERSION)
    collector = processes.StandardSelfplayCollector(learner, opponent, workers=1)
    try:
        assert 'historical_runtime_projection' not in metadata[0]
        assert metadata[1]['historical_runtime_projection'] == VERSION
        projected = StandardInferencePolicy(SimpleNamespace(**metadata[1]), batcher=None)
        assert type(projected.encoder) is Runtime213IdentityEncoder
    finally:
        for role in collector.connections + collector.worker_connections:
            for connection in role:
                connection.close()
