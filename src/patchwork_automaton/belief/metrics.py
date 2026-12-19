"""First-draw and exact last-card scoring. NLL is in natural log units."""

import numpy as np

METRICS = ('nll', 'sample_hit', 'top_hit', 'brier')


def compare(rows):
    """Columns 0..3 score the model, 4..7 the count-weighted reference."""
    rows = np.asarray(rows)
    if not len(rows):
        return {'positions': 0}
    model, base = np.split(np.mean(rows, axis=0, dtype=np.float64), 2)
    return dict(
        positions=int(len(rows)),
        model=dict(zip(METRICS, model.tolist())),
        random=dict(zip(METRICS, base.tolist())),
        nll_gain_bits=float((base[0] - model[0]) / np.log(2.0)),
        perplexity_reduction=float(1.0 - np.exp(model[0] - base[0])),
        sample_hit_lift=float(model[1] / base[1] - 1.0) if base[1] else None,
        top_hit_gain_over_random=float(model[2] - base[1]),
    )


def groups(corp, frames, scores):
    """All masks are fixed by observable phase or hand size."""
    points = corp.points[frames]
    n = points[:, 1]
    turn = corp.events[corp.eoffset[corp.games_for_frame[frames]] + points[:, 0], 0]
    return {
        key: compare(scores[mask])
        for key, mask in dict(
            hand=n > 0,
            single=n == 1,
            multi=n > 1,
            early=(n > 0) & (turn <= 3),
            late=(n > 0) & (turn >= 7),
            fresh=(n == 1) & ((points[:, 4] & 1) > 0),
            held_count=(n == 1) & ((points[:, 4] & 2) > 0),
        ).items()
    }


def bootstrap(corp, frames, scores, draws=2000, seed=42):
    """Cluster bootstrap over matches. Both seats and all turns move together."""
    _, g = np.unique(corp.games[corp.games_for_frame[frames], 1], return_inverse=True)
    n = int(g.max()) + 1
    stats = np.stack(
        [
            np.bincount(g, weights=x, minlength=n)
            for x in (
                np.ones(len(g)),
                (scores[:, 4] - scores[:, 0]) / np.log(2.0),
                scores[:, 1] - scores[:, 5],
                scores[:, 2] - scores[:, 6],
                scores[:, 2] - scores[:, 5],
            )
        ],
        axis=1,
    )
    rng = np.random.default_rng(seed)
    bs = np.concatenate(
        [stats[rng.integers(n, size=(min(25, draws - i), n))].sum(1) for i in range(0, draws, 25)]
    )
    names = ['bits', 'sample_advantage', 'top_advantage_vs_mode', 'top_advantage_vs_sample']
    return dict(
        matches=n,
        replicates=draws,
        intervals=dict(
            zip(names, np.percentile(bs[:, 1:] / bs[:, :1], [2.5, 97.5], axis=0).T.tolist())
        ),
    )
