"""Offline, one-way conversion of the two pinned Keras checkpoints to Rust tables.

This uses the training environments' loaders and lookup dictionaries. No
Python interpreter or TensorFlow service is needed for gameplay.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from patchwork_automaton.belief.shared.api import JointSampler
from patchwork_automaton.belief.schema import SCALE
from patchwork_automaton.neural.standard_policy import StandardPolicy
from patchwork_automaton.neural.standard_features import FIELDS

ACTORS = {
    '5bcd7f66ae653503da4b3f890c79ebdb4c527d91dee9f6d0c99d1800f449fede': '74ba1b24e9e61ffaea1c13b6792a2e299d6d489284a01499a36e0d7e1cc1b999',
    '8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971': '0c7ef5c6a981dc4e11ea804d66369503a837702ac3113620aa405a88f2d056ff',
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    path.write_text(
        json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n'
    )


class Store:
    def __init__(self, fp):
        self.fp = fp
        self.shapes = {}

    def put(self, name, value):
        x = np.ascontiguousarray(value, dtype='<f4')
        if not np.isfinite(x).all() or name in self.shapes:
            raise ValueError(name)
        self.shapes[name] = (self.fp.tell() // 4, list(x.shape))
        self.fp.write(x.tobytes())

    def layer(self, name, layer):
        for i, weight in enumerate(layer.get_weights()):
            self.put(f'{name}.{i}', weight)


def convert(actor, belief, out):
    # The pinned actors use the external match-v6 runtime and its live encoder.
    # Import its version-specific tables only when exporting those models.
    from patchwork_automaton.replay import (
        action_semantics as sem,
        converter_config,
        native_action_features as actions,
        runtime_213,
        runtime_225,
    )
    from patchwork_automaton.replay.hartford_native_features import NEW_DECISIONS

    if ACTORS.get(sha(actor)) != sha(actor.with_suffix('.manifest.json')):
        raise ValueError('Wrong actor')
    out.mkdir(parents=True, exist_ok=False)
    model = StandardPolicy.load(actor).model
    config = converter_config.configuration(tuple(model.native_cards), live=True)
    write(out / 'encoder.json', config)
    live = sem._indices()[0]
    write(
        out / 'semantics.json',
        dict(
            fields=sorted(FIELDS),
            new=runtime_213.NEW_FIELDS,
            decisions=sorted(NEW_DECISIONS),
            categories=sorted(runtime_225.NEW_CREATURE_TYPES),
            intrinsic=sem.ability_metadata()['intrinsic_sources'],
            basic=[actions.KEY_INDEX[sem._intrinsic_result(i)['key']] for i in range(6)],
            abilities=[
                [name, slot, kind, actions.KEY_INDEX[key]]
                for (name, slot, kind), key in live.items()
            ],
            productions={
                actions.KEY_INDEX[key]: qty
                for key, qty in sem._fixed_productions().items()
                if key in actions.KEY_INDEX
            },
            keys={
                k: i for k, i in actions.KEY_INDEX.items() if k.startswith(('counter:', 'mode:'))
            },
        ),
    )
    with (out / 'weights.f32').open('wb') as f:
        tables = Store(f)
        a = model.actor
        for key in (
            'node_embedding',
            'local_embedding',
            'context_embedding',
            'relation_embedding',
            'node_projection',
            'message_projection',
            'global_projection',
            'hidden',
            'score',
        ):
            tables.layer('actor.' + key, getattr(a, key))
        for key in ('identity', 'node', 'hidden', 'output_layer'):
            tables.layer('identity.' + key, getattr(a.residual, key))
        sampler = JointSampler.load(belief)
        net = sampler.engine.net
        cards = sampler.allocator.cards
        # Static tables are identical for every game.
        for key, value in dict(
            cards=cards,
            event_cards=net.event_card(cards),
            card_keys=net.card_key(cards),
            card_bias=net.base_bias(cards),
            list_keys=sampler.allocator.keys,
            scale=SCALE,
            prior=net.prior,
        ).items():
            tables.put(key, value)
        for key in (
            'event',
            'gru1',
            'gru2',
            'node',
            'node_out',
            'board',
            'join',
            'clock',
            'recent',
            'side',
            'mix',
            'n1',
            'expand',
            'contract',
            'n2',
            'copy_head',
            'family_head',
            'condition',
            'slot',
            'decode',
        ):
            tables.layer(key, getattr(net, key))
        vocab = json.loads((belief / 'vocab.json').read_text())
        traits = np.load(belief / 'traits.npy')
        tables.put('traits', traits)
    bank = sampler.engine.bank
    write(
        out / 'bank.json',
        dict(
            names=sampler.names,
            traits=vocab['features'],
            caps=bank.space.caps.tolist(),
            tags=bank.tags.tolist(),
            families=len(bank.space.labels),
            log_prior=bank.priors[0, 0].tolist(),
            corrections=sampler.calibration['public'][1].tolist(),
            decks=[row[row[:, 1] > 0].tolist() for row in bank.cat.decks],
        ),
    )
    write(out / 'tables.json', tables.shapes)
    inputs = [
        actor,
        actor.with_suffix('.manifest.json'),
        *(
            belief / k
            for k in (
                'vocab.json',
                'traits.npy',
                'fit/best.json',
                'fit/best.npz',
                'lists/bank.json',
                'calibration.json',
            )
        ),
    ]
    write(
        out / 'manifest.json',
        dict(
            version=1,
            inputs={str(p): sha(p) for p in inputs},
            files={p.name: sha(p) for p in sorted(out.glob('*'))},
            training_signature=sampler.engine.signature,
        ),
    )
    print(
        'EXPORTED',
        len(bank.tags),
        len(sampler.names),
        len(tables.shapes),
        sha(out / 'manifest.json'),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('actor', 'belief', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    convert(**vars(parser.parse_args()))
