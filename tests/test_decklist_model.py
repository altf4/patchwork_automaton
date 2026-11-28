"""The new deck inputs preserve parent weights and survive replay batching."""
import asyncio
from dataclasses import replace

import numpy as np
import pytest

from patchwork_automaton.replay import decklist_features as decklists
from patchwork_automaton.replay.arena_hartford_native import Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog, pack


def decision():
    typ = 'ClientMessageType_SubmitAttackersReq'
    response = dict(index=0, seat=1, response_type=typ, response=dict(type=typ))
    prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
        dict(attackerInstanceId=10, legalDamageRecipients=[dict(playerSystemSeatId=2)])]))
    return Projector({}).convert(response, {}, prompt).decisions[0]


def view(mode, own=(), opponent=()):
    first, second = decklists.ARM_STATUS[mode]
    return dict(version=1, mode=mode, own=dict(status=first, cards=list(own)),
                opponent=dict(status=second, cards=list(opponent)))


def test_physical_names_and_explicit_status_are_canonical():
    encoder = NativeEncoder(catalog([]), visibility_mode='C')
    physical = 'Aclazotz, Deepest Betrayal // Temple of the Dead'
    names = (physical, 'Aclazotz, Deepest Betrayal', 'TEMPLE OF THE DEAD')
    assert {encoder.deck_identity_id(n) for n in names} == {encoder.base.identity_id(physical)}
    assert not encoder.deck_identity_id('Seed Suture')  # three possible physical cards
    first = view('C', [('Forest', 4), (names[1], 1), (names[2], 1)])
    atom = decision()
    atom.raw['decklist_visibility'] = first
    record = atom.encode(encoder)
    first['own']['cards'].reverse()
    reordered = atom.encode(encoder)
    for name in decklists.ARRAYS:
        np.testing.assert_array_equal(getattr(record, name), getattr(reordered, name))
    np.testing.assert_array_equal(record.deck_status, [2, 1])
    np.testing.assert_array_equal(record.deck_splits, [0, 2, 2])
    assert dict(zip(record.deck_card_ids, record.deck_copy_counts, strict=True)) == {
        encoder.deck_identity_id('Forest'): 4, encoder.deck_identity_id(physical): 2}


@pytest.mark.parametrize('mutate', [
    lambda v: v.update(mode='B'),
    lambda v: v.update(version=True),
    lambda v: v['opponent'].update(status='complete'),
    lambda v: v['opponent'].update(cards=[['Island', 1]]),
    lambda v: v['own'].update(cards=[['Island', True]]),
    lambda v: v['own'].update(cards=[['Island', -1]]),
    lambda v: v['own'].update(cards=[['unknown card name', 1]]),
])
def test_wrong_disclosures_are_rejected(mutate):
    encoder = NativeEncoder(catalog([]), visibility_mode='A')
    raw = view('A', [('Forest', 1)])
    mutate(raw)
    with pytest.raises(ValueError):
        decklists.seat_arrays(dict(decklist_visibility=raw), 'A', encoder.deck_identity_id)


def test_replay_batch_transfer_checkpoint_and_compiled_inference(tmp_path):
    tf = pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.batching import InferenceBatcher
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic, TensorStore, transfer_decklist

    cards = catalog([])
    parent = HartfordNativeActorCritic(cards)
    parent(parent.example_inputs())
    model = transfer_decklist(parent, 'C')
    encoder = NativeEncoder(cards, visibility_mode='C')
    atom = decision()
    atom.raw['decklist_visibility'] = view('C', [('Forest', 3)], [])
    before = atom.encode(encoder)
    atom.raw['decklist_visibility'] = view('C', [('Forest', 3)], [('Island', 2)])
    after = atom.encode(encoder)
    packed = pack([before, after])
    np.testing.assert_array_equal(packed['deck_splits'], [0, 1, 1, 2, 3])
    with pytest.raises(ValueError, match='schemas or visibility arms'):
        pack([before, atom.encode(NativeEncoder(cards))])
    with pytest.raises(ValueError, match='packed decklist'):
        pack([replace(after, deck_copy_counts=np.array([3, -2], np.int32))])
    store = TensorStore(packed)
    reordered = store.batch(tf.constant([1, 0, 1], tf.int32))
    np.testing.assert_array_equal(reordered['deck_side'], [0, 1, 2, 4, 5])
    np.testing.assert_array_equal(reordered['deck_copy_counts'], [3, 2, 3, 3, 2])
    batch = store.batch(tf.range(2))
    np.testing.assert_array_equal(model(batch)['logits'][0], model(batch)['logits'][1])
    with tf.GradientTape() as tape:
        state = model.actor.encode_state(batch)[1]
        difference = tf.reduce_sum(state[1] - state[0])
    gradient = tape.gradient(difference, model.actor.deck_projection.kernel)
    assert float(tf.norm(gradient)) > 0.
    model.actor.deck_projection.kernel.assign(gradient)
    trained_states = model.actor.encode_state(batch)[1]
    assert not np.array_equal(trained_states[0], trained_states[1])

    path = tmp_path / 'policy.keras'
    StandardPolicy(model).save(path)
    restored = StandardPolicy.load(path)
    assert restored.model.input_format == decklists.VERSION
    assert restored.model.visibility_mode == restored.encoder.visibility_mode == 'C'
    np.testing.assert_array_equal(restored.model(batch)['logits'], model(batch)['logits'])

    async def check_live():
        batcher = InferenceBatcher(restored.model, max_batch=2)
        # Poll the event loop while the TF replica starts in a worker thread.
        startup = asyncio.create_task(batcher.start())
        while not startup.done():
            await asyncio.sleep(.01)
        await startup
        try:
            output = batcher.compiled(packed)
            np.testing.assert_allclose(output['logits'], model(batch)['logits'], atol=1e-6)
        finally:
            await batcher.close()
    asyncio.run(check_live())


def test_factored_actions_receive_same_view_live_and_direct(monkeypatch):
    from types import SimpleNamespace
    pytest.importorskip('tensorflow')
    from patchwork_automaton.core import Handle
    from patchwork_automaton.neural.rustmage_observation import learning_observation
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.standard_inference import StandardInferencePolicy

    monkeypatch.setenv('PATCHWORK_NATIVE_ENCODER', 'python')
    encoder = NativeEncoder(catalog([]), visibility_mode='B')
    raw = dict(decision().raw, turn=1, actions=[dict(kind='ChooseX', value=0)], decision='x',
               x_choice=dict(card=dict(card=10, generation=1), intervals=[dict(minimum=0, maximum=999)]),
               decklist_visibility=view('B', [('Island', 5)], [('Forest', 2)]))
    game = SimpleNamespace(session='test', handle=Handle('rustmage', 'game', 'test'), _raw=lambda viewer: raw)
    obs = learning_observation(game, raw['actor'])
    model = SimpleNamespace(input_format=decklists.VERSION, visibility_mode='B', native_cards=encoder.cards,
                            feature_spec=encoder.feature_spec, memory_size=0)
    expected = decklists.seat_arrays(raw, 'B', encoder.deck_identity_id)
    class Recorder:
        def __init__(self):
            self.records = []
        def predict(self, data, **kwargs):
            record = data['_compact']
            for name in decklists.ARRAYS:
                np.testing.assert_array_equal(getattr(record, name), expected[name])
            self.records.append(record)
            return dict(logits=np.zeros((1, len(record.roles))), value=np.zeros((1, 1)),
                        memory_out=np.zeros((1, 0)))
    for policy_type in (StandardInferencePolicy, StandardPolicy):
        batcher = Recorder()
        policy = policy_type(model, batcher=batcher, greedy=True)
        result = policy.act(obs)
        assert result.response.value == 0
        assert len(batcher.records) == 3
