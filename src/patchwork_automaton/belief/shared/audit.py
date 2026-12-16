"""Replay redacted observations through the inference API and check complete worlds."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import os
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..recognition.audit import reconstruct
from ..recognition.cohort import boundaries
from ..recognition.conditioning import evidence, law
from ..recognition.data import Dataset
from ..recognition.posterior import labels_for
from ..recognition.public import encode
from ..recognition.worlds import panel
from ..sampler import HiddenObject, UnsupportedPosition, check_position
from ..schema import FACE, EXILE, digest, save_json
from .api import JointSampler
from .hands import infer, sample_score
from .reference import decoder
from .objects import slots
from .predict import frame_inputs, single_inputs


def position_at(d, frame, lookup):
    p, options = reconstruct(d, frame, lookup)
    c = d.c
    # Only the public kind and origin of each placeholder are needed.
    a = c.qoffset[frame]
    events = c.slots[a : a + c.points[frame, 3], 1:]
    extra = tuple(
        HiddenObject('obj' + str(i), int(zone), int(origin))
        for i, (zone, origin) in enumerate(events)
        if zone > 1
    )
    p = replace(p, hidden=extra)
    return p, options


def verify(p, worlds, exposed):
    for v in worlds:
        assert len(v.hand) == p.events[-1, 5] and len(v.library) == p.events[-1, 7]
        assert Counter(p.known_hand) <= Counter(v.hand)
        assert all(v.library[i] == c for i, c in p.known_library)
        assert set(v.objects) == {o.key for o in p.hidden}
        for o in p.hidden:
            assert o.known is None or v.objects[o.key] == o.known
            assert o.allowed is None or v.objects[o.key] in o.allowed
        total = Counter([*v.hand, *v.library, *exposed, *v.objects.values()])
        if total != Counter(dict(v.deck.main)):
            raise ValueError('Violation of deck conservation')


def constrain(p, w):
    # Use a synthetic world to make internally consistent partial facts.
    fixed = tuple((i, w.library[i]) for i in sorted({0, len(w.library) - 1})) if w.library else ()
    choices = [card for card, _ in w.deck.main]
    hidden = tuple(
        replace(o, known=w.objects[o.key])
        if i % 2
        else replace(o, allowed=frozenset([w.objects[o.key], choices[-1]]))
        for i, o in enumerate(p.hidden)
    )
    return replace(p, hidden=hidden, known_hand=w.hand[:1], known_library=fixed)


def timing(rows):
    data = np.asarray(rows, dtype=float)
    data = np.column_stack([data, data.sum(1)])
    return {
        k: dict(zip(('median_ms', 'p95_ms'), np.quantile(1000 * data[:, i], [0.5, 0.95]).tolist()))
        for i, k in enumerate(('predict', 'allocate', 'total'))
    }


def verify_draws(d, tool, recorded):
    """Replay the same list coins and hand coins through the batch evaluator."""
    f = np.array([frame for frame, _, _ in recorded], np.int32)
    width = int(d.c.points[f, 1].max())
    coins = np.zeros((len(f), 64, width + 1))
    hands = np.zeros((len(f), 64, width), np.int32)
    ids = np.empty((len(f), 64), np.int32)
    for j, (frame, size, draws) in enumerate(recorded):
        coins[j, :, : size + 1] = np.random.default_rng(400 + int(frame)).random((64, size + 1))
        hands[j, :, :size] = [v.hand for v in draws]
        ids[j] = [v.list_id for v in draws]
    z, chosen = infer(d, f, tool.engine, tool.calibration['match'][1], coins, batch=32)
    model = decoder(tool.engine.net, tool.engine.bank.cat)
    _, samples = sample_score(d, f, model, z, coins, chosen, batch=32, return_samples=True)
    mismatch = (samples != hands).any(2)
    different = chosen != ids
    # Differences in floating-point reduction order can move a coin across
    # a CDF boundary. Keep exact counts in the receipt.
    if (mismatch | different).mean() > 1.0e-3:
        raise ValueError('Portable sampler disagrees with the study')
    return dict(
        worlds=int(ids.size),
        different_decks=int(different.sum()),
        different_hands=int(mismatch.sum()),
    )


def check(d, tool, split=2, scale=1):
    rng = np.random.default_rng(811)
    _, ordinary = panel(d, split)
    early = d.g[d.game[ordinary], 3] == 1
    lookup = {d.g[g, 0]: g for g in np.flatnonzero(d.g[:, 3] == 1)}
    rare, _, zone, _ = slots(d.c, split)
    candidates = [
        ('first', ordinary[early], 128),
        ('later', ordinary[~early], 128),
        ('face', np.unique(rare[zone == FACE]), 48),
        ('exile', np.unique(rare[zone == EXILE]), 48),
    ]
    if split == 2:
        ref = Path(os.environ['O']) / 'test'
        f = boundaries(d, d.c.splits[split])
        np.testing.assert_array_equal(f, np.load(ref / 'frames.npy'))
        candidates.append(('unsupported', f[~np.load(ref / 'supported.npy')], 32))
    rows = []
    omitted = 0
    for label, subset, n in candidates:
        required = max(2, int(n * scale))
        count = 0
        for frame in rng.permutation(subset):
            p, options = position_at(d, frame, lookup)
            placeholders = np.sum((p.board[:, 0] == 2) & np.isin(p.board[:, 1], (1, 5, 8)))
            if placeholders != len(p.hidden):
                omitted += 1
                continue
            size, shown, _ = check_position(p, len(tool.names))
            assert size == d.p.size[frame]
            rows.append((label, frame, p, options, shown))
            count += 1
            if count == required:
                break
        assert count == required
    errors = defaultdict(float)
    recorded = []
    clocks = defaultdict(list)
    counts = Counter()
    worlds = Counter()

    def compare(k, a, b):
        delta = float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.0))
        if not np.isfinite(delta) or delta > 1.0e-4:
            raise ValueError(f'{k} maximum difference {delta}')
        errors[k] = max(errors[k], delta)

    start = time.monotonic()
    for lo in range(0, len(rows), 32):
        group = rows[lo : lo + 32]
        f = np.array([r[1] for r in group], np.int32)
        x = frame_inputs(d, f)
        shown = d.p.public[f]
        batch = tool.engine.read(x, shown)
        w, correction = tool.calibration['match']
        q = batch.consensus(x, w)
        bins = labels_for(x)
        for j, (label, frame, p, options, exposed) in enumerate(group):
            size = int(d.p.size[frame])
            inputs = single_inputs(p, encode(p, len(tool.names), size, exposed, **options))
            for k in ('first', 'friends', 'seq', 'seen', 'ours', 'extra'):
                np.testing.assert_array_equal(inputs[k][0], x[k][j])
            np.testing.assert_array_equal(inputs['events'][0], x['events'][j, : len(p.events)])
            np.testing.assert_array_equal(inputs['objects'], x['objects'][x['owner'] == j])
            stamp = time.monotonic()
            plan = tool.infer(p, mode='match', **options)
            ready = time.monotonic()
            assert plan.supported == bool(batch.compatible[j])
            if label == 'unsupported':
                assert not plan.supported
            if plan.supported:
                ix, mass = law(
                    evidence(
                        tool.engine.bank, x['extra'][j], shown[j], batch.neural, batch.prior, j
                    ),
                    correction[bins[j]],
                )
                np.testing.assert_array_equal(ix, plan.deck._distribution[0])
                compare('mass', mass, plan.deck._distribution[1])
            else:
                try:
                    plan.sample(1, rng)
                except UnsupportedPosition:
                    pass
                else:
                    raise ValueError('Should decline unavailable catalogue lists')
                plan = tool.infer(p, mode='match', allow_repair=True, **options)
            compare('history', batch.history[j, : len(p.events)], plan.output.history[0])
            compare('z', batch.z[j], plan.output.z[0])
            compare('copies', q.copies[j], plan.deck._prob)
            before = time.monotonic()
            draws = plan.sample(64, np.random.default_rng(400 + int(frame)))
            stop = time.monotonic()
            verify(p, draws, exposed)
            if label in ('first', 'later'):
                recorded.append((frame, int(p.events[-1, 5]), draws))
            counts[label] += 1
            mode = 'ordinary' if label in ('first', 'later') else label
            worlds[mode] += len(draws)
            if counts[label] > 4 and plan.supported:
                clocks[mode].append([ready - stamp, stop - before])
            if counts[label] <= 3:
                assert plan.sample(64, np.random.default_rng(400 + int(frame))) == draws
            if counts[label] <= 16 and plan.supported:
                known = constrain(p, draws[0])
                assigned = tool.infer(known, mode='match', **options)
                compare('private_isolation', assigned.output.z, plan.output.z)
                values = assigned.sample(32, rng)
                verify(known, values, exposed)
                worlds['partially_known'] += len(values)
        if lo % 96 == 0:
            print('AUDIT', lo + len(group), round(time.monotonic() - start, 2), flush=True)
    return dict(
        signature=tool.engine.signature,
        split=split,
        positions=len(rows),
        by_group=dict(counts),
        incomplete_slot_metadata_skipped=omitted,
        worlds=dict(worlds),
        checked=sum(worlds.values()),
        matched_draws=verify_draws(d, tool, recorded),
        max_deltas=dict(errors),
        timing={k: timing(v) for k, v in clocks.items()},
        seconds=time.monotonic() - start,
        source=digest(Path(__file__)),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('audit.json'))
    args = p.parse_args()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    d = Dataset(Path(os.environ['O']) / 'features')
    tool = JointSampler.load(args.root)
    if tool.engine.signature['data'] != d.hash or tuple(d.c.names) != tool.names:
        raise ValueError('Wrong public data')
    result = check(d, tool)
    save_json(args.out, result)
    print('CHECKED', result['checked'], result['max_deltas'], result['timing']['ordinary'])
