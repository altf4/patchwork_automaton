"""Re-run the original whole-hand decoder and audit paired draws and inventories."""

from pathlib import Path
import argparse

import numpy as np
import tensorflow as tf

from ..blind import PublicInference, list_keys
from ..hands import Draw, multiset_hits
from ..network import norm
from ..schema import save_json, digest
from ..train import configure
from .benchmark import DRAW_SEED, DRAWS
from .core import Inputs
from .panels import get_panel, selected, slice_panel
from .scoring import paired


def check_inventory(counts, names, hand):
    r, j, p = np.nonzero(hand)
    found = names[r, j] == hand[r, j, p, None]
    if np.any(found.sum(1) != 1):
        raise ValueError('Unknown card')
    remaining = counts.copy()
    np.subtract.at(remaining, (r, j, found.argmax(1)), 1)
    if np.any(remaining < 0):
        raise ValueError('Hand exceeds deck inventory')
    return remaining


def check(d, folder):
    panel = get_panel(d, 2)
    chosen = selected(d, panel)
    f = panel.frames[chosen]
    np.testing.assert_array_equal(f, np.load(folder / 'frames.npy'))
    hands = np.load(folder / 'history.npy', mmap_mode='r')
    deck = np.load(folder / 'lists.npy', mmap_mode='r')
    oracle = Draw(d.model)
    keys, ids = list_keys(d.model, d.catalog)
    idtable = ids.numpy()
    h = d.c.points[f, 1].astype(np.int32)
    rng = np.random.default_rng(DRAW_SEED)
    width = int(h.max())
    z, q = PublicInference(d.model).encode(d.c, f, 2)
    maximum = float(np.max(np.abs(z - d.public.context[f])))
    diff = dict(original=0, cached=0)
    credits = []
    checked = 0
    for i in range(0, len(f), 128):
        cut = slice(i, i + 128)
        frames = f[cut]
        x = slice_panel(panel, chosen[cut])
        n = len(frames)
        uniforms = rng.random((n, DRAWS, width + 1))
        cached = tf.constant(d.public.context[frames])
        for name, obs, query in [
            ('original', z[cut], q[cut]),
            ('cached', cached, norm(d.model.list_query(cached))),
        ]:
            decoded = oracle.generate(
                obs,
                query,
                keys,
                ids,
                x['index'],
                x['prior'],
                x['log'],
                x['pool'],
                x['valid'],
                h[cut],
                uniforms,
            ).numpy()[0]
            diff[name] += int(np.any(decoded != hands[cut, :, : decoded.shape[2]], axis=2).sum())
            if name == 'original':
                credits.append(multiset_hits(decoded, d.truth(frames)).mean(1) / h[cut])
        names = idtable[deck[cut]]
        same = (x['index'][:, None, :] == deck[cut, :, None]) & x['valid'][:, None, :]
        if np.any(same.sum(2) != 1):
            raise ValueError('A sampled deck was not in the proposal set')
        inventory = x['pool'][np.arange(n)[:, None], same.argmax(2)]
        rest = check_inventory(inventory, names, hands[cut])
        if np.any(rest.sum(2) != d.c.events[d.now[frames], 7, None]):
            raise ValueError('Inconsistent library size')
        checked += n * DRAWS
    new_score = np.load(folder / 'history.npz')['matched']
    old_score = np.concatenate(credits)
    published = 0.16641553147734786
    np.testing.assert_allclose(old_score.mean(), published, atol=3.0 / checked)
    result = dict(
        hands=checked,
        max_context_error=maximum,
        changed_hands=diff,
        published=published,
        original=float(old_score.mean()),
        cached=float(new_score.mean()),
        absolute_difference=float(abs(old_score.mean() - new_score.mean())),
    )
    if max(diff.values()) > 0.001 * checked:
        raise ValueError('Decoder mismatch')
    return result


def stability(d, reference, replicate):
    a = reference / 'primary'
    b = replicate / 'primary'
    f = np.load(a / 'frames.npy')
    np.testing.assert_array_equal(f, np.load(b / 'frames.npy'))
    if digest(a / 'history.npy') == digest(b / 'history.npy'):
        raise ValueError('Expected fresh random draws')
    match = d.c.games[d.c.games_for_frame[f], 1]
    rows = {}
    for name in (
        'history',
        'hard',
        'rank',
        'rank_only',
        'attention',
        'tactical',
        'slots',
        'control',
    ):
        original = np.load(a / (name + '.npz'))
        repeat = np.load(b / (name + '.npz'))
        base = np.load(b / 'history.npz')
        for key in ('nll', 'hit', 'top', 'brier'):
            np.testing.assert_allclose(original[key], repeat[key], atol=1e-6)
        rows[name] = {
            key: dict(
                first=float(original[key].mean()),
                repeat=float(repeat[key].mean()),
                paired=paired(repeat[key] - base[key], match),
            )
            for key in ('matched', 'count_score')
        }
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecasts', type=Path, default=Path('test'))
    p.add_argument('--repeat', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    configure(42)
    d = Inputs()
    summary = check(d, args.forecasts / 'primary')
    print('LEGACY', summary, flush=True)
    if args.repeat:
        summary['repeat'] = stability(d, args.forecasts, args.repeat)
        print('REPEAT', summary['repeat']['rank'], flush=True)
    save_json(args.out, summary)
