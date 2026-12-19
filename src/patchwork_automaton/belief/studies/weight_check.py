"""Post-study controls for separating list weighting from hand sharpening."""

import argparse
from pathlib import Path

import numpy as np

from ..schema import digest, read_json, save_json
from ..train import configure
from .benchmark import collect
from .core import Inputs
from .forecast import Forecast, public_inputs
from .panels import get_panel, selected
from .scoring import analytical, dense, paired
from .summaries import inspect_forecasts, write_csv

SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)


class Check(Forecast):
    """The two forecasts differ only in public list weights and optional shift."""

    save_arm = 'exposure'

    def __init__(self, d, panel, rank, scale):
        super().__init__(d, panel, rank_root=rank, ranking_only=True)
        if scale not in SCALES:
            raise ValueError('Unknown hand shift scale')
        self.scale = scale

    def forward(self, x, more):
        a, p, _ = super().forward(x, more)
        # Keep the original learned hand decoder in the exposure control.
        freq, zeros = p['random']
        new, correction = p['rank']
        return a, dict(exposure=(freq, zeros), scaled=(new, self.scale * correction)), None


def choose(d, rank, target):
    panel = get_panel(d, 1)
    idx = selected(d, panel, 14757)
    if not np.all(d.split[panel.frames[idx]] == 1):
        raise ValueError('Only validation examples may select the scale')
    net = Forecast(d, panel, rank_root=rank, ranking_only=True)
    losses = []
    for j in range(0, len(idx), 128):
        part = idx[j : j + 128]
        x, more = public_inputs(d, net.hosts, panel, part)
        a, p, _ = net.forward(x, more)
        w, shift = p['rank']
        ids = a['ids'].numpy()
        y = d.truth(panel.frames[part])
        batch = []
        for s in SCALES:
            mass = net.marginal(x, a, w, s * shift)
            stats = analytical(dense(ids, mass.numpy(), len(d.c.names)), y, d.catalog.background)
            batch.append(stats['nll'])
        losses.append(np.column_stack(batch))
    score = np.mean(np.concatenate(losses), axis=0, dtype=float)
    np.testing.assert_allclose(score[-1], read_json(rank / 'result.json')['validation'], atol=2e-5)
    choice = dict(
        split=1,
        frames=len(idx),
        grid=SCALES,
        nll=score.tolist(),
        scale=SCALES[int(np.argmin(score))],
        rank=digest(rank / 'best.npz'),
        inputs=d.meta,
        criterion='lowest validation first-card log loss on the original ranker selection set',
        source=digest(Path(__file__)),
    )
    target.mkdir(parents=True, exist_ok=False)
    save_json(target / 'selection.json', choice)
    print('Validation', choice['frames'], score, 'scale', choice['scale'], flush=True)


def run(args):
    configure(42)
    d = Inputs()
    if args.selection is None:
        choose(d, args.rank, args.out)
        return
    frozen = read_json(args.selection)
    if (
        frozen['split'] != 1
        or frozen['inputs'] != d.meta
        or frozen['rank'] != digest(args.rank / 'best.npz')
        or frozen['source'] != digest(Path(__file__))
        or tuple(frozen['grid']) != SCALES
        or frozen['scale'] != SCALES[int(np.argmin(frozen['nll']))]
    ):
        raise ValueError('Invalid validation selection')
    panel = get_panel(d, 2)
    net = Check(d, panel, args.rank, frozen['scale'])
    rows = []
    for name in ('primary', 'one', 'full'):
        dest = args.out / name
        collect(d, panel, net, name, dest)
        f, new = inspect_forecasts(d, dest, 2)
        expected, old = inspect_forecasts(d, args.forecasts / name, 2)
        np.testing.assert_array_equal(f, expected)
        match = d.c.games[d.c.games_for_frame[f], 1]
        predictions = {**old, **new}
        for arm, reference in (
            ('exposure', 'history'),
            ('rank', 'exposure'),
            ('rank_only', 'exposure'),
            ('scaled', 'history'),
            ('scaled', 'rank'),
            ('scaled', 'rank_only'),
        ):
            for metric in (
                'matched',
                'count_score',
                'any_hit',
                'exact',
                'hit',
                'top',
                'nll',
                'brier',
            ):
                if metric not in predictions[arm]:
                    continue
                a, b = predictions[arm][metric], predictions[reference][metric]
                rows.append(
                    dict(
                        panel=name,
                        positions=len(f),
                        scale=net.scale,
                        arm=arm,
                        reference=reference,
                        metric=metric,
                        score=a.mean(dtype=float),
                        baseline=b.mean(dtype=float),
                        **paired(a - b, match),
                    )
                )
        write_csv(args.out / 'weight-check.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--selection', type=Path)
    p.add_argument('--forecasts', type=Path, default=Path('test'))
    p.add_argument('--rank', type=Path, default=Path('fit/rank-verified'))
    run(p.parse_args())
