"""Replay public prefixes through the portable weighted sampler and compare offline estimates."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.sampler import Position, UnsupportedPosition, check_position
from patchwork_automaton.belief.schema import digest, save_json, MAX_SLOTS, S
from patchwork_automaton.belief.studies import transitions
from patchwork_automaton.belief.studies.core import Inputs, load_weights
from patchwork_automaton.belief.studies.filter_eval import DEPTH
from patchwork_automaton.belief.studies.opponent import Behavior
from patchwork_automaton.belief.studies.particle import Likelihood, trajectories
from patchwork_automaton.belief.studies.weighted_hands import WeightedHands, public_chain
from patchwork_automaton.belief.studies.timing import percentiles


def observation(d, frame):
    """Public event stream, public board at each previous boundary and nothing else."""
    c = d.c
    game = c.games_for_frame[frame]
    start = c.eoffset[game]
    events = c.events[start : d.now[frame] + 1].astype(np.int32)
    earlier = []
    indices = []
    for f in range(frame, max(-1, frame - DEPTH - 1), -1):
        if c.games_for_frame[f] != game:
            break
        a = c.ooffset[f]
        board = c.objects[a : a + c.points[f, 2]].astype(np.int32)
        p = Position(events[: d.now[f] - start + 1], board)
        try:
            _, exposed, _ = check_position(p, len(c.names))
        except UnsupportedPosition:
            if f == frame:
                raise
            break
        known = d.public.public[f]
        np.testing.assert_array_equal(sorted(exposed, reverse=True), known[known > 0])
        earlier.append(p)
        indices.append(f)
    return earlier[::-1], np.asarray(indices[::-1])


def verify(args):
    if tf.config.list_physical_devices('GPU'):
        raise RuntimeError('Run the CPU check with CUDA_VISIBLE_DEVICES=-1')
    tf.keras.utils.set_random_seed(42)
    w = WeightedHands.load(args.bundle)
    d = Inputs()
    links = transitions.load(d, Path('links'))
    full = Behavior(d)
    full(
        dict(
            hand=tf.ones([1, MAX_SLOTS], tf.int32),
            z=tf.zeros([1, 192]),
            state=tf.ones([1, S], tf.int32),
        )
    )
    folder = Path('fit/opponent')
    meta = load_weights(folder, full, d.meta, 'opponent')
    if meta['sha256'] != digest(args.bundle / 'opponent/best.npz'):
        raise ValueError('Different opponent')
    likelihood = Likelihood(full, d, np.load(folder / 'reference.npy'))
    frames = np.load('test/primary/frames.npy')
    seed = 79238
    positions = np.random.default_rng(seed).choice(frames, args.positions + 5, replace=False)
    if not np.all(d.split[positions] == 2):
        raise ValueError('Wrong split')
    errors = []
    elapsed = []
    plain = []
    active = []
    depth = []
    effects = []
    draw_count = 0
    spend_count = 0
    world_count = 64
    for j, f in enumerate(positions):
        prefix, ix = observation(d, int(f))
        current = prefix[-1]
        earlier = prefix[:-1]
        chain = public_chain(prefix, len(w.names))
        for local, official in zip(chain[2], links, strict=True):
            np.testing.assert_array_equal(local[1:], official[ix[1:]])
        memory = w.memory()
        memory.update(current.events)
        rng = np.random.default_rng(j + 223)
        begin = perf_counter()
        _, base = w.ranked.infer(current, world_count, rng, mode='scaled', memory=memory)
        midpoint = perf_counter()
        measured = w.infer(
            current, world_count, np.random.default_rng(j + 223), earlier=earlier, memory=memory
        )
        end = perf_counter()
        if tuple(base) != measured.worlds:
            raise ValueError('The weighting operation changed the proposed worlds')
        hand = np.zeros((1, world_count, MAX_SLOTS), np.int16)
        hand[0, :, : current.events[-1, 5]] = [world.hand for world in base]
        exposed = d.public.public[f]
        copies = Counter(int(i) for i in exposed if i)
        for world in measured.worlds:
            if Counter(world.hand + world.library) + copies != Counter(dict(world.deck.main)):
                raise ValueError('World inventory mismatch')
        evidence, mode, spent = trajectories(
            d, links, np.array([f]), hand, likelihood, rng, depth=DEPTH
        )
        if (
            measured.updates != (mode == transitions.ACT).sum()
            or measured.draws != (mode == transitions.DRAW).sum()
        ):
            raise ValueError('Observation count mismatch')
        scores = evidence[0, :, :, 0].sum(0, dtype=float) * w.strength
        mass = np.exp(scores - scores.max())
        weights = mass / mass.sum()
        np.testing.assert_allclose(measured.weights, weights, atol=2e-6, rtol=1e-6)
        if j >= 5:
            errors.append(np.max(np.abs(measured.weights - weights)))
            plain.append(1000 * (midpoint - begin))
            elapsed.append(1000 * (end - midpoint))
            active.append(measured.updates > 0)
            depth.append(measured.updates)
            effects.append(measured.effective_size)
            draw_count += int(measured.draws > 0)
            spend_count += int(spent.any())
        if j % 64 == 0:
            print('Checked', j, 'positions', flush=True)
    report = dict(
        positions=args.positions,
        worlds=world_count,
        seed=seed,
        warmups=5,
        assignments=world_count * args.positions,
        same_worlds=True,
        copy_inventory=True,
        evidence=int(sum(active)),
        with_draw=draw_count,
        with_spend=spend_count,
        mean_updates=float(np.mean(depth)),
        max_weight_error=float(max(errors)),
        mean_effective_size=float(np.mean(effects)),
        timing_ms=dict(
            plain=percentiles(plain),
            weighted=percentiles(elapsed),
            extra=percentiles(np.subtract(elapsed, plain)),
        ),
        sampling='64 candidate limit, scaled hand adjustment, CPU, updated public GRU memory',
        sampler=digest(args.bundle / 'src/patchwork_automaton/belief/studies/weighted_hands.py'),
        inputs=d.meta,
        source=digest(Path(__file__)),
    )
    save_json(args.out, report)
    print(
        'Checked',
        args.positions,
        'maximum probability error',
        report['max_weight_error'],
        'median ms',
        report['timing_ms']['weighted']['p50'],
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--positions', type=int, default=256)
    verify(p.parse_args())
