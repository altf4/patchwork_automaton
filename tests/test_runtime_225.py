"""New runtime admission preserves frozen tensors and rejects unsupported state."""
from copy import deepcopy
import pytest
from patchwork_automaton.backends.rustmage import runtime_observation_schema
from patchwork_automaton.errors import UnsupportedInteraction
from patchwork_automaton.hartford import runtime_225
from patchwork_automaton.hartford.hartford_native_features import NativeEncoder, catalog
from patchwork_automaton.hartford.historical_identity_runtime import Runtime213IdentityEncoder
from patchwork_automaton.hartford.native_playback import RustNativeEncoder, library_path
from test_historical_identity_runtime import position, assert_records_equal


def upgraded(obs):
    raw = dict(deepcopy(obs.native), schema=225, catalogue=runtime_225.CATALOGUE,
               exiled_copy_grants=[], source_play_uses=[])
    return obs._replace(native=raw)


@pytest.mark.parametrize('decision', ['attackers', 'blockers'])
def test_frozen_learner_and_historical_tensors_and_manifests_match(decision):
    before = position(decision)
    after = upgraded(before)
    saved = deepcopy(after.native)
    encoders = [NativeEncoder(catalog([])), Runtime213IdentityEncoder()]
    if library_path().is_file():
        encoders.append(RustNativeEncoder(catalog([])))
    for encoder in encoders:
        manifest = encoder.manifest()
        a, b = encoder.encode(before), encoder.encode(after)
        assert a.responses == b.responses
        assert_records_equal(a.arrays['_compact'], b.arrays['_compact'])
        assert encoder.manifest() == manifest
    assert after.native == saved
    assert after.native['schema'] == 225


@pytest.mark.parametrize('field', ['exiled_copy_grants', 'source_play_uses', 'catalogue'])
def test_unrepresented_or_unpinned_state_fails_in_both_encoders(field):
    obs = upgraded(position())
    obs.native[field] = 'unknown' if field == 'catalogue' else [{'unsupported': True}]
    for encoder in [NativeEncoder(catalog([])), Runtime213IdentityEncoder()]:
        with pytest.raises(UnsupportedInteraction):
            encoder.encode(obs)


def test_runtime_revision_is_explicit_and_original_revision_is_preserved(monkeypatch):
    monkeypatch.setenv('PATCHWORK_RUSTMAGE_RUNTIME_REVISION', runtime_225.RUNTIME_REVISION)
    assert runtime_observation_schema() == 225
    monkeypatch.setenv('PATCHWORK_RUSTMAGE_RUNTIME_REVISION', '0ddbc78533db881eee69004ee319aa409a84c2df')
    assert runtime_observation_schema() == 213
    monkeypatch.setenv('PATCHWORK_RUSTMAGE_RUNTIME_REVISION', 'unreviewed')
    with pytest.raises(UnsupportedInteraction):
        runtime_observation_schema()


@pytest.mark.parametrize("nested", [False, True])
def test_new_creature_type_choices_keep_responses_without_aliasing_known_types(nested):
    from dataclasses import replace
    from types import MappingProxyType
    from patchwork_automaton.core import Option
    from patchwork_automaton.neural.standard_features import CATEGORIES
    obs = upgraded(position())
    names = ('Human', 'Aenar', 'Vulcan')
    assert not (runtime_225.NEW_CREATURE_TYPES & set(CATEGORIES['creature_type']))
    options = tuple(Option(f'action:{i}', 'finite', name,
                          dict(action=(dict(kind='ChooseEntryValue', value=MappingProxyType({'CreatureType': name}))
                                       if nested else dict(kind='ChooseCreatureType', creature_type=name))))
                    for i, name in enumerate(names))
    obs = obs._replace(decision=replace(obs.decision, kind='creature_type_choice', options=options),
                       native=dict(obs.native, decision='creature_type_choice'))
    encoders = [NativeEncoder(catalog([])), Runtime213IdentityEncoder()]
    if library_path().is_file():
        encoders.append(RustNativeEncoder(catalog([])))
    for encoder in encoders:
        choices = encoder.expand_options(obs.decision)
        encoded = encoder.encode(obs, choices=choices)
        assert encoded.responses == tuple(response for response, _ in choices)
        assert len(encoded.responses) == len(names)
        assert obs.decision.options == options
    known = dict(kind='ChooseCreatureType', creature_type='Human')
    assert runtime_225.project_categories(known) == known
    for name in runtime_225.NEW_CREATURE_TYPES:
        original = dict(kind='ChooseCreatureType', creature_type=name)
        assert runtime_225.project_categories(original)['creature_type'] is None
        assert original['creature_type'] == name
