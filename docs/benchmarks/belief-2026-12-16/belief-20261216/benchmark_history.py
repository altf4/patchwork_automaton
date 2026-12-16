"""Paired timings for the shipped belief sampler. Run in the experiment directory.

Use PYTHONPATH=$PWD/verified/src on Raytracer. Model and catalogue loading,
data extraction, and precomputing *previous* memory are outside timed regions.
Each method gets the same validation prefix, hand size and planning seed.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from patchwork_automaton.belief.data import Corpus
from patchwork_automaton.belief.network import load_model
from patchwork_automaton.belief.retrieval import Catalog
from patchwork_automaton.belief.sampler import (
    BeliefSampler,
    PublicMemory,
    check_position,
)
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.worlds import position_from_corpus


def describe(data):
    x = np.asarray(data)
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        p90=float(np.percentile(x, 90)),
        min=float(x.min()),
        max=float(x.max()),
    )


def measure(rows):
    keys = ['snapshot', 'incremental', 'replay']
    x = np.array([[r[k] for k in keys] for r in rows])
    assert np.isfinite(x).all() and x.min() > 0
    ret = {k: describe(v) for k, v in zip(keys, x.T)}
    rng = np.random.default_rng(42)
    sel = rng.integers(len(x), size=(4000, len(x)))
    means = x[sel].mean(axis=1)
    for i in [1, 2]:
        ret[keys[i]]['mean_delta_ms'] = float((x[:, i] - x[:, 0]).mean())
        ret[keys[i]]['ratio_of_means'] = float(x[:, i].mean() / x[:, 0].mean())
        ret[keys[i]]['ratio_interval'] = np.percentile(
            means[:, i] / means[:, 0], [2.5, 97.5]
        ).tolist()
    return ret


def examples(corpus, cat, count):
    meta = read_json('analysis/validation/summary.json')
    assert meta['split'] == 1 and meta['pack_sha256'] == digest(corpus.path / 'packed.json')
    frames = np.load('analysis/validation/frames.npy')
    lengths = np.load('analysis/validation/lengths.npy')
    seen = set()
    for f in np.random.default_rng(607).permutation(frames[lengths > 0]):
        g = corpus.games_for_frame[f]
        match = int(corpus.games[g, 1])
        if match in seen or f == corpus.foffset[g]:
            continue
        assert corpus.games[g, 2] == 1
        p = position_from_corpus(corpus, f)
        if (p.board[:, 0] == 2).any() or p.hidden:
            continue
        size, _, reserve = check_position(p, len(corpus.names))
        # Share warm public compatibility lookups between all variants.
        assert len(cat.compatible(size, tuple(sorted(reserve)))[0])
        prior = int(corpus.points[f - 1, 0]) + 1
        assert corpus.games_for_frame[f - 1] == g and 0 < prior < len(p.events)
        yield p, prior
        seen.add(match)
        if len(seen) == count:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--positions', type=int, default=128)
    parser.add_argument('--draws', type=int, nargs='+', default=[1, 128])
    parser.add_argument('--device', choices=['CPU', 'GPU'], default='GPU')
    args = parser.parse_args()
    if args.device == 'CPU':
        tf.config.set_visible_devices([], 'GPU')
    else:
        assert tf.config.list_physical_devices('GPU')
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.experimental.set_synchronous_execution(True)
    c = Corpus('pack', verify=False)
    ident = c.receipt['vocab_sha256']
    cat = Catalog.load(Path('analysis/catalog.npz'), ident)
    samplers = {}
    training = {}
    for name in ('history', 'snapshot'):
        d = Path('models/run1') / name
        result = read_json(d / 'result.json')
        weights = d / 'best.npz'
        model = load_model(weights, c.traits, ident)
        assert digest(weights) == result['best_sha256']
        assert args.device in model.cards().device
        samplers[name] = BeliefSampler(model, cat, c.names)
        hist = read_json(d / 'epochs.json')
        training[name] = dict(
            parameters=model.count_params(),
            npz_bytes=weights.stat().st_size,
            epoch=result['best_epoch'],
            sha256=digest(weights),
            seconds=result['seconds'],
            epochs=result['epochs'],
            train_seconds=sum(e['train_seconds'] for e in hist),
        )
    samplers['incremental'] = samplers['replay'] = samplers['history']
    sync = getattr(tf.test.experimental, 'sync_devices', lambda: None)
    data = list(examples(c, cat, args.positions + 6))
    assert len(data) == args.positions + 6
    rng = np.random.default_rng(909)
    timings = []
    start = time.perf_counter()
    maximum_error = 0.0
    for index, (position, prior) in enumerate(data):
        memory = PublicMemory(samplers['history'])
        memory.update(position.events[:prior])
        sync()
        record = dict(
            events=len(position.events),
            increment=len(position.events) - prior,
            hand=int(position.events[-1, 5]),
            turn=int(position.events[-1, 0]),
        )
        for k in rng.permutation([0, *args.draws]).tolist():
            stat = {}
            contexts = {}
            for mode in rng.permutation(['snapshot', 'incremental', 'replay']).tolist():
                model = samplers[mode]
                mem = copy.copy(memory) if mode == 'incremental' else None
                prng = np.random.default_rng(77001 + index)
                sync()
                before = time.perf_counter_ns()
                if k:
                    worlds = model.sample(position, k, prng, limit=256, memory=mem)
                else:
                    z, query, states = model.context(position, memory=mem)
                    contexts[mode] = (z.numpy(), query.numpy())
                sync()
                stat[mode] = (time.perf_counter_ns() - before) * 1.0e-6
                if k:
                    assert len(worlds) == k
                    assert all(len(w.hand) == record['hand'] for w in worlds)
            if k == 0:
                for u, v in zip(contexts['incremental'], contexts['replay']):
                    np.testing.assert_allclose(u, v, atol=4.0e-5)
                    maximum_error = max(maximum_error, float(np.abs(u - v).max()))
            record['worlds_' + str(k) if k else 'encoder'] = stat
        if index >= 6:
            timings.append(record)
        if len(timings) and len(timings) % 32 == 0:
            print(len(timings), round(time.perf_counter() - start, 1), 's', flush=True)
    result = dict(
        device=args.device,
        tensorflow=tf.__version__,
        warmup=6,
        positions=args.positions,
        selection='distinct validation matches, prior boundary, no hidden objects',
        max_proposals=256,
        training=training,
        max_context_error=maximum_error,
        ms={},
        input={
            k: describe([r[k] for r in timings]) for k in ['events', 'increment', 'hand', 'turn']
        },
        elapsed_seconds=time.perf_counter() - start,
    )
    for key in ['encoder'] + ['worlds_' + str(k) for k in args.draws]:
        result['ms'][key] = measure([r[key] for r in timings])
        print(
            key,
            [(k, round(t['mean'], 3), round(t['median'], 3)) for k, t in result['ms'][key].items()],
        )
    out = Path('analysis') / ('timing_' + args.device.lower() + '.json')
    result['measurements'] = timings
    save_json(out, result)
    print('OK', out, maximum_error)


if __name__ == '__main__':
    main()
