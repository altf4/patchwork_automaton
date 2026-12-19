"""The static rules source is independent of the runtime and learned ID order."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from patchwork_automaton.neural import card_traits, identity_features
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, ROLE, catalog


SHORT = 'New Front'
FULL = 'New Front // New Back'


def exported_table():
    names = list(card_traits.FEATURE_NAMES)
    features = list(card_traits.traits_for('Lightning Strike'))
    aliases = {SHORT: FULL, FULL: FULL}
    row = dict(identity=FULL, features=features, mana_value=2)
    data = dict(schema=1, feature_names=names, unknown_traits=list(card_traits.UNKNOWN_TRAITS),
                aliases=aliases, cards=[row])
    payload = dict(feature_names=names, unknown_traits=data['unknown_traits'], aliases=aliases,
                   cards=[(FULL, features, 2)])
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    data['manifest'] = dict(card_traits.PACKAGED_MANIFEST, card_count=1, traits_sha256=digest,
                            rustmage_revision='a' * 40, observation_schema=255)
    return data


def test_rejects_wrong_layout_mask_or_content():
    for error, key in [('layout', 'feature_names'), ('layout', 'unknown_traits'),
                       ('contents do not match', 'aliases')]:
        data = exported_table()
        if key == 'aliases':
            data[key]['Another'] = FULL
        else:
            data[key][0] = 1
        with pytest.raises(ValueError, match=error):
            card_traits._validate_export(data, card_traits.FEATURE_NAMES, card_traits.UNKNOWN_TRAITS)


def test_refresh_preserves_descriptors_and_reaches_native_inputs(tmp_path):
    export = tmp_path / 'traits.json'
    export.write_text(json.dumps(exported_table()))
    legacy = NativeEncoder(catalog([SHORT])).manifest()
    assert legacy['base']['card_traits'] == card_traits.PACKAGED_MANIFEST
    assert 'identity_aliases_sha256' not in legacy
    # The catalogue is chosen once per Python process, as with a game worker.
    env = dict(os.environ, PATCHWORK_CARD_TRAITS=str(export),
               PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
    subprocess.run([sys.executable, __file__, legacy['fingerprint'],
                    legacy['base']['identity']['vocabulary_sha256']], env=env, check=True)


def check_worker(old_fingerprint, old_ids):
    from test_native_action_semantics import board
    from patchwork_automaton.neural.compact_standard import dense
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    from patchwork_automaton.replay.converter_config import configuration
    from patchwork_automaton.replay.native_playback import VerifiedEncoder, library_path

    cards = catalog([SHORT])
    conf = configuration(cards)
    live = configuration(cards, live=True)
    for key in ('aliases', 'traits', 'mana_values', 'unknown_traits'):
        assert conf[key] == live[key]
    manifest = conf['encoder']
    assert manifest['fingerprint'] != old_fingerprint
    assert manifest['base']['identity']['vocabulary_sha256'] == old_ids
    assert manifest['base']['observation_schema'] == card_traits.PACKAGED_MANIFEST['observation_schema']
    assert manifest['base']['card_traits']['observation_schema'] == 255
    assert manifest['base']['identity']['descriptors']['feature_traits_sha256'] == (
        card_traits.PACKAGED_MANIFEST['traits_sha256'])
    assert identity_features.descriptor_matrix().shape[0] == len(cards)
    assert conf['aliases'][FULL] == conf['aliases'][SHORT] == SHORT
    assert conf['mana_values'][SHORT] == conf['mana_values'][FULL] == 2
    assert conf['traits'][SHORT] == conf['traits'][FULL] and any(conf['traits'][SHORT])
    encoder = VerifiedEncoder if library_path().is_file() else NativeEncoder
    for names in ([SHORT], [SHORT, FULL]):
        vocab = catalog(names)
        model_input = encoder(vocab)
        assert all(model_input.base.identity_id(name) == i for i, name in enumerate(vocab, 1))
        for name, hidden in ((SHORT, False), (FULL, False), (SHORT, True)):
            raw = board(name)
            raw['announcing'] = None
            raw['objects'][0]['faceDown'] = hidden
            record = Atomic(raw, [dict(kind='AnnounceCast', card=20)], (0,)).encode(model_input)
            slot = record.identity_roles[0, 0]
            expected = vocab.index(name if name in vocab else SHORT) + 1
            assert record.identity_ids[slot] == (0 if hidden else expected)
            node = dense(record.nodes, ROLE)[record.identity_base_nodes[slot]]
            traits = card_traits.UNKNOWN_TRAITS if hidden else conf['traits'][SHORT]
            np.testing.assert_array_equal(node[1:1+len(traits)], np.asarray(traits, np.float32))


if __name__ == '__main__':
    check_worker(*sys.argv[1:])
