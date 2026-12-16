"""Verify the public joint sampler against the offline model on held-out prefixes."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf
from patchwork_automaton.belief.schema import MAX_SLOTS, digest, save_json
from patchwork_automaton.belief.studies import transitions
from patchwork_automaton.belief.studies.core import Inputs
from patchwork_automaton.belief.studies.filter_eval import DEPTH
from patchwork_automaton.belief.studies.forecast import public_inputs
from patchwork_automaton.belief.studies.joint_eval import JointForecast
from patchwork_automaton.belief.studies.panels import get_panel, selected
from patchwork_automaton.belief.studies.particle import Likelihood, trajectories
from patchwork_automaton.belief.studies.timing import percentiles
from joint_sampler import JointHands
from validate_worlds import observation


def compare(args):
    if tf.config.list_physical_devices('GPU'):
        raise ValueError('Use CUDA_VISIBLE_DEVICES=-1 for CPU timings')
    tf.keras.utils.set_random_seed(42)
    engine = JointHands(args.bundle, Path('fit/joint'))
    d = Inputs()
    links = transitions.load(d, Path('links'))
    evaluator = Likelihood(engine.opponent.likelihood.net, d, np.load('fit/opponent/reference.npy'))
    panel = get_panel(d, 2)
    seed, count, warmup = 60852, 64, 5
    selection = np.random.default_rng(seed).choice(
        selected(d, panel), args.positions + warmup, replace=False
    )
    # The reference encoder only has to visit the games used in this check.
    panel.eligible = selection
    panel.ix = panel.frames[selection]
    ref = JointForecast(d, panel, Path('fit/joint'), Path('fit/rank-verified'))
    if engine.selected != ref.receipts['joint']:
        raise ValueError('Wrong joint checkpoint')
    errors = []
    small = active = 0
    times = {'joint': [], 'joint_weighted': [], 'scaled_weighted': []}
    for j, at in enumerate(selection):
        frame = int(panel.frames[at])
        prefix, _ = observation(d, frame)
        now = prefix[-1]
        mem = engine.memory()
        mem.update(now.events)
        draw_seed = 840 + j

        def draw():
            return np.random.default_rng(draw_seed)

        trials = {}
        for mode in np.random.default_rng(412 + j).permutation(list(times)):
            then = perf_counter()
            if mode == 'scaled_weighted':
                world = engine.opponent.infer(
                    now, count, draw(), earlier=prefix[:-1], memory=mem.deck
                )
            else:
                world = engine.infer(
                    now,
                    count,
                    draw(),
                    earlier=prefix[:-1],
                    memory=mem,
                    update=mode == 'joint_weighted',
                )
            if j >= warmup:
                times[mode].append(1000 * (perf_counter() - then))
            trials[mode] = world
        got = trials['joint_weighted']
        if trials['joint'].worlds != got.worlds:
            raise ValueError('Likelihood weighting changed the worlds')
        np.testing.assert_allclose(trials['joint'].weights, 1 / count)
        indices = np.array([a.list_id for a in got.worlds])
        np.testing.assert_array_equal(
            indices, [a.list_id for a in trials['scaled_weighted'].worlds]
        )
        # Recompute both causal windows and both encoders independently from the
        # reference pack. Catalogue subsampling must use the same random variate.
        loc = np.array([at])
        x, extra = public_inputs(d, ref.hosts, panel, loc)
        x = ref.use_public_context(x, loc)
        seen = d.public.public[frame]
        shown = seen[seen > 0].tolist()
        h, n = map(int, now.events[-1, [5, 7]])
        rng = draw()
        if panel.counts[at] > 64:
            deck, prior, log, pool = d.catalog.candidates(h + n + len(shown), shown, 64, rng)
            x.update(
                index=tf.constant(deck[None], tf.int32),
                valid=tf.ones([1, len(deck)], tf.bool),
                pool=tf.constant(pool[None], tf.float32),
                prior=tf.constant(prior[None], tf.float32),
                log=tf.constant(log[None], tf.float32),
            )
        elif j >= warmup:
            small += 1
        _, estimates, _ = ref.forward(x, extra)
        weights, delta = estimates['joint_rank']
        proposal, ds = ref.generate.draw(
            x['z'],
            x['index'],
            x['pool'],
            weights,
            delta,
            x['state'][:, 5],
            rng.random((1, count, h + 1)),
            tf.constant(False),
        )
        np.testing.assert_array_equal(indices, ds.numpy()[0])
        np.testing.assert_array_equal(proposal.numpy()[0], [a.hand for a in got.worlds])
        for a in got.worlds:
            inv = Counter(dict(a.deck.main))
            inv.subtract([*shown, *a.hand])
            if any(v < 0 for v in inv.values()) or inv.total() != n:
                raise ValueError('Bad card inventory')
            np.testing.assert_array_equal(a.library, rng.permutation(list(inv.elements())))
        padded = np.zeros((1, count, MAX_SLOTS), np.int16)
        padded[:, :, :h] = proposal.numpy()
        trace, modes, _ = trajectories(
            d, links, np.array([frame]), padded, evaluator, rng, depth=DEPTH
        )
        if (
            got.updates != (modes == transitions.ACT).sum()
            or got.draws != (modes == transitions.DRAW).sum()
        ):
            raise ValueError('Bad transition count')
        score = engine.opponent.strength * trace[0, :, :, 0].sum(0, dtype=float)
        probability = np.exp(score - score.max())
        probability /= probability.sum()
        np.testing.assert_allclose(got.weights, probability, rtol=1e-6, atol=2e-6)
        if j >= warmup:
            errors.append(float(np.max(np.abs(got.weights - probability))))
            active += int(got.updates > 0)
        if j % 32 == 0:
            print('Checked', j, 'positions', flush=True)
    report = dict(
        positions=args.positions,
        seed=seed,
        worlds=count,
        assignments=count * args.positions,
        exhaustive_pool=small,
        subsampled_pool=args.positions - small,
        with_evidence=active,
        exact_decks=True,
        exact_hands=True,
        exact_libraries=True,
        max_weight_error=max(errors),
        timing_ms={k: percentiles(v) for k, v in times.items()},
        warmup=warmup,
        timing='Raytracer CPU, one thread, shared public prefix cached, 64 candidates and 64 worlds',
        inputs=d.meta,
        joint=engine.selected['sha256'],
        rank=ref.receipts['rank']['sha256'],
        sampler=digest(Path(__file__).with_name('joint_sampler.py')),
        source=digest(Path(__file__)),
    )
    save_json(args.out, report)
    print('Passed', report['assignments'], 'worlds', report['timing_ms'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--positions', type=int, default=128)
    compare(p.parse_args())
