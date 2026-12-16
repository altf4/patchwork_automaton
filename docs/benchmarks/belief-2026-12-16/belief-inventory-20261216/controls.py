"""On Raytracer, freeze public predictions and independently replay both controls."""
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.recognition.conditioning import evidence, law
from patchwork_automaton.belief.recognition.data import Dataset
from patchwork_automaton.belief.recognition.hands import STATS, select_lists
from patchwork_automaton.belief.recognition.posterior import labels_for
from patchwork_automaton.belief.recognition.worlds import panel, LIMIT
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.shared.calibrate import checked
from patchwork_automaton.belief.shared.hands import sample_score
from patchwork_automaton.belief.shared.predict import JointPredictor, frame_inputs
from patchwork_automaton.belief.shared.reference import coins, decoder
from patchwork_automaton.belief.studies.benchmark import DRAWS, DRAW_SEED
from patchwork_automaton.belief.train import configure

J = Path(os.environ['J'])
PRIVATE = Path('private')
PUB = Path('results')
RECEIPT = J / 'hands/receipt.json'
ORIGINAL = J / 'hands/private.npz'


def setup():
    configure(42)
    d = Dataset(Path(os.environ['O']) / 'features')
    root, f = panel(d, 2)
    engine = JointPredictor.load(J / 'fit', J / 'lists', d.c.traits, d.info['vocab'])
    table = checked(J / 'calibration.json', engine.signature)
    receipt = read_json(RECEIPT)
    assert receipt['frames'] == digest(root / 'frames.npy')
    assert receipt['frames'] == 'e1928b7da277c2fce7224676b932da6c457c576f72b3542b357cd8d0bcbf9b72'
    assert receipt['calibration'] == digest(J / 'calibration.json')
    assert receipt['signature'] == engine.signature and engine.signature['data'] == d.hash
    assert engine.signature['network'] == 'e52790b07d2433ed640f5bffbf338eabcb6efa7222e46c29e0d4812d5071583a'
    assert receipt['matches'] == receipt['positions'] == len(f) == 12000
    assert (DRAWS, DRAW_SEED, LIMIT) == (receipt['draws'], receipt['seed'], 256) == (64, 4242, 256)
    assert len(engine.bank.tags) == 38978
    with np.load(ORIGINAL) as old:
        np.testing.assert_array_equal(old['frames'], f)
    return d, f, engine, table['match'][1], coins(d, f)


def precompute(d, f, engine, corrections, u):
    """Cache only information available to the public sampler."""
    z, extras, weights, base = [], [], [], []
    delta = np.lib.format.open_memmap(
        PRIVATE / 'delta.npy', mode='w+', dtype='float32', shape=(len(f), engine.space.width)
    )
    odds = np.lib.format.open_memmap(
        PRIVATE / 'odds.npy', mode='w+', dtype='float64', shape=(len(f), len(engine.space.labels))
    )
    for lo in range(0, len(f), 128):
        sub = f[lo:lo+128]
        x = frame_inputs(d, sub, 'match')
        shown = d.p.public[sub]
        output = engine.read(x, shown)
        z.append(output.z.numpy())
        bins = labels_for(x)
        extras.append(x['extra'])
        weights.append(corrections[bins])
        delta[lo:lo+len(sub)] = output.neural.copies - output.prior.copies
        p, q = output.neural.family.astype(float), output.prior.family.astype(float)
        odds[lo:lo+len(sub)] = np.clip(np.log(p + 1.e-7) - np.log(q + 1.e-7), -5., 5.)
        for j, extra in enumerate(x['extra']):
            raw = evidence(engine.bank, extra, shown[j], output.neural, output.prior, j)
            ids, prob = law(raw, corrections[bins[j]])
            base.append(select_lists(ids, prob, u[lo+j, :, 0]))
        if lo % 2048 == 0:
            print('Encoded', lo+len(sub), 'of', len(f), flush=True)
    delta.flush()
    odds.flush()
    z = np.concatenate(z)
    baseline = np.asarray(base, np.int32)
    with np.load(ORIGINAL) as old:
        np.testing.assert_array_equal(baseline, old['joint_indices'])
    np.savez(PRIVATE / 'predictions.npz', z=z, extra=np.concatenate(extras),
             weights=np.concatenate(weights), base=baseline, public=d.p.public[f], coins=u[:, :, 0])
    return z, baseline


def run():
    start = time.monotonic()
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    PUB.mkdir(exist_ok=True)
    d, f, engine, corrections, u = setup()
    print('Verified inputs', engine.signature, tf.config.list_physical_devices('GPU'), flush=True)
    model = decoder(engine.net, engine.bank.cat)
    z, baseline = precompute(d, f, engine, corrections, u)
    print('Baseline deck choices reproduced', baseline.size, flush=True)
    rows = {}
    for arm, source, ids in [('current', 'joint', baseline), ('true', 'given_joint', None)]:
        values = sample_score(d, f, model, z, u, ids)
        with np.load(ORIGINAL) as old:
            for k in STATS:
                np.testing.assert_array_equal(values[k], old[source + '_' + k])
        print(arm, 'verified', {k: round(values[k].mean(), 8) for k in STATS}, flush=True)
        rows.update({arm + '_' + k: v for k, v in values.items()})
    np.savez(PRIVATE / 'controls.npz', **rows)
    files = ['controls.npz', 'delta.npy', 'odds.npy', 'predictions.npz']
    save_json(PUB / 'controls.json', dict(
        previous=digest(RECEIPT), reference=digest(ORIGINAL), signature=engine.signature,
        verified_per_position=list(STATS), verified_deck_draws=int(baseline.size),
        seed=DRAW_SEED, draws=DRAWS, frames=read_json(RECEIPT)['frames'],
        matches=len(f), limit=LIMIT, catalogue=len(engine.bank.tags),
        tf=tf.__version__, numpy=np.__version__, gpu=tf.config.experimental.get_device_details(
            tf.config.list_physical_devices('GPU')[0]).get('device_name', 'GPU'),
        files={k: digest(PRIVATE / k) for k in files}, code=digest(Path(__file__)),
        protocol=digest('protocol.md'), seconds=time.monotonic() - start))
    print('Done in', round(time.monotonic() - start, 1), 'seconds', flush=True)


if __name__ == '__main__':
    run()
