"""Paired closed-list forecasts. Store per-position outputs on the experiment host only."""

import argparse
from pathlib import Path
import time
from collections import defaultdict

import numpy as np
import tensorflow as tf

from ..schema import digest, save_json, MAX_SLOTS
from ..train import configure
from .core import Inputs, source_hashes
from .forecast import Forecast, public_inputs
from .panels import get_panel, selected
from .scoring import analytical, dense, direct_role_probs, empirical, expected_lists

DRAW_SEED = 4242
DRAWS = 64


def include(d, panel, group):
    if group == 'primary':
        return selected(d, panel)
    if group == 'one':
        return panel.eligible[d.c.points[panel.ix, 1] == 1]
    if group == 'full':
        return panel.eligible
    raise ValueError(group)


def collect(d, panel, forecaster, group, folder, batch=128, smoke=0, draw_seed=DRAW_SEED):
    started = time.monotonic()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    chosen = include(d, panel, group)
    if smoke:
        chosen = chosen[:smoke]
    f = panel.frames[chosen]
    sampling = group != 'full'
    width = int(d.c.events[d.now[f], 5].max())
    rng = np.random.default_rng(draw_seed)
    rows = defaultdict(lambda: defaultdict(list))
    samples = {}
    if sampling:
        base = np.lib.format.open_memmap(
            folder / (getattr(forecaster, 'save_arm', 'history') + '.npy'),
            mode='w+',
            shape=(len(f), DRAWS, MAX_SLOTS),
            dtype=np.int16,
        )
        lists = np.lib.format.open_memmap(
            folder / 'lists.npy', mode='w+', shape=(len(f), DRAWS), dtype=np.int32
        )
    for start in range(0, len(chosen), batch):
        cut = slice(start, start + batch)
        where = chosen[cut]
        frames = f[cut]
        n = len(where)
        x, extra = public_inputs(d, forecaster.hosts, panel, where)
        if hasattr(forecaster, 'use_public_context'):
            x = forecaster.use_public_context(x, where)
        a, predictions, direct = forecaster.forward(x, extra)
        sizes = x['state'][:, 5]
        # Use common random numbers across methods. Advance once per observation.
        if sampling:
            u = rng.random((n, DRAWS, width + 1))
        ids = a['ids'].numpy()
        pool = x['pool'].numpy()
        vocab = len(d.c.names)
        marginals = {}
        for arm, (weights, delta) in predictions.items():
            p = forecaster.marginal(x, a, weights, delta, neutral=arm == 'random')
            marginals[arm] = dense(ids, p.numpy(), vocab)
            if sampling:
                hands, selected_deck = forecaster.generate.draw(
                    x['z'],
                    x['index'],
                    x['pool'],
                    weights,
                    delta,
                    sizes,
                    u,
                    tf.constant(arm == 'random'),
                )
                samples[arm] = hands.numpy().astype(np.int16)
                if arm == getattr(forecaster, 'save_arm', 'history'):
                    base[cut, :, : samples[arm].shape[-1]] = samples[arm]
                    lists[cut] = selected_deck.numpy()
        # No answer or actual list was read by the predictor.
        truth = d.truth(frames)
        np.testing.assert_array_equal(sizes.numpy(), (truth > 0).sum(1))
        for arm in predictions:
            scores = analytical(marginals[arm], truth, d.catalog.background)
            if sampling:
                scores.update(empirical(samples[arm], truth, d.role))
                if arm in ('rank', 'history', 'random', 'rank_initial', 'joint'):
                    scores.update(expected_lists(d, frames, ids, pool, predictions[arm][0].numpy()))
            for key, value in scores.items():
                rows[arm][key].append(value)
        if direct is not None:
            for key, value in direct_role_probs(d, frames, truth, direct.numpy()).items():
                rows['roles'][key].append(value)
        if start == 0 or (start // batch + 1) % 25 == 0:
            print(
                'BENCH', group, start + n, len(f), round(time.monotonic() - started, 2), flush=True
            )
    if sampling:
        base.flush()
        lists.flush()
    np.save(folder / 'frames.npy', f)
    means = {}
    for arm, score in rows.items():
        dat = {k: np.concatenate(v) for k, v in score.items()}
        if any(not np.isfinite(v).all() for v in dat.values()):
            raise FloatingPointError(arm)
        if arm != 'roles':
            means[arm] = {key: float(v.mean()) for key, v in dat.items()}
            print(
                'RESULT',
                group,
                arm,
                ' '.join(
                    f'{key}={v:.7f}'
                    for key, v in means[arm].items()
                    if key in ('nll', 'hit', 'top', 'matched', 'count_score', 'list_overlap')
                ),
                flush=True,
            )
        np.savez(folder / (arm + '.npz'), **dat)
    protocol = dict(
        inputs=d.meta,
        checkpoints={k: v['sha256'] for k, v in forecaster.receipts.items()},
        sources=source_hashes(),
        files={p.name: digest(p) for p in folder.glob('*.np*')},
        split=panel.split,
        group=group,
        positions=len(f),
        supported=len(panel.ix),
        total=len(panel.frames),
        draws=DRAWS if sampling else 0,
        draw_seed=draw_seed,
        candidates=panel.info['limit'],
        smoke=smoke,
        seconds=time.monotonic() - started,
        means=means,
    )
    save_json(folder / 'receipt.json', protocol)
    print('FINISH', group, round(protocol['seconds'], 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=int, choices=[1, 2], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--wide', action='store_true')
    p.add_argument('--draw-seed', type=int, default=DRAW_SEED)
    p.add_argument('--joint', type=Path)
    p.add_argument('--rank', type=Path)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument(
        '--groups', nargs='+', choices=['primary', 'one', 'full'], default=['primary', 'one']
    )
    args = p.parse_args()
    configure(42)
    d = Inputs()
    panel = get_panel(d, args.split)
    if args.wide:
        from ..blind import Panel

        if args.joint or args.split != 2:
            raise ValueError('Wide catalogue sensitivity uses the frozen test ranker')
        panel = Panel(d.root / 'analysis/wide', d.c, d.catalog)
        if panel.split != args.split or panel.info['limit'] != 256:
            raise ValueError('Wrong sensitivity panel')
        forecaster = Forecast(d, panel, rank_root=args.rank, ranking_only=True)
    elif args.joint:
        from .joint_eval import JointForecast

        forecaster = JointForecast(d, panel, args.joint, args.rank)
    else:
        forecaster = Forecast(d, panel, rank_root=args.rank)
    for group in args.groups:
        collect(
            d, panel, forecaster, group, args.out / group, args.batch, args.smoke, args.draw_seed
        )


if __name__ == '__main__':
    main()
