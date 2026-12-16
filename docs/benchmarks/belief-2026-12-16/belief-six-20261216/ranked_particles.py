"""Does direct importance weighting still help after improving the deck posterior?"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.schema import MAX_SLOTS, S, digest, read_json, save_json
from patchwork_automaton.belief.train import configure
from patchwork_automaton.belief.studies import transitions
from patchwork_automaton.belief.studies.benchmark import include, DRAW_SEED, DRAWS
from patchwork_automaton.belief.studies.core import Inputs, load_weights
from patchwork_automaton.belief.studies.filter_eval import paths
from patchwork_automaton.belief.studies.forecast import Forecast, public_inputs
from patchwork_automaton.belief.studies.opponent import Behavior
from patchwork_automaton.belief.studies.panels import get_panel
from patchwork_automaton.belief.studies.particle import Likelihood
from patchwork_automaton.belief.studies.scoring import paired
from patchwork_automaton.belief.studies.summaries import inspect_forecasts, write_csv
from weighted_filter import evaluator


def sample(d, panel, net, chosen, scale):
    frames = panel.frames[chosen]
    width = int(d.c.events[d.now[frames], 5].max())
    rng = np.random.default_rng(DRAW_SEED)
    outputs = {
        arm: np.zeros((len(frames), DRAWS, MAX_SLOTS), np.int16)
        for arm in ('rank_only', 'rank', 'scaled')
    }
    for i in range(0, len(frames), 128):
        cut = slice(i, i + 128)
        x, extra = public_inputs(d, net.hosts, panel, chosen[cut])
        _, preds, _ = net.forward(x, extra)
        u = rng.random((len(frames[cut]), DRAWS, width + 1))
        w, correction = preds['rank']
        preds['scaled'] = (w, scale * correction)
        listed = None
        for arm in outputs:
            weight, delta = preds[arm]
            hand, deck = net.generate.draw(
                x['z'],
                x['index'],
                x['pool'],
                weight,
                delta,
                x['state'][:, 5],
                u,
                tf.constant(False),
            )
            if listed is not None:
                np.testing.assert_array_equal(listed, deck.numpy())
            listed = deck.numpy()
            outputs[arm][cut, :, : hand.shape[-1]] = hand.numpy()
    return outputs


def run(dest):
    configure(42)
    d = Inputs()
    chosen = read_json('weighted/selection.json')
    calibration = read_json('weight-val/selection.json')
    rank = Path('fit/rank-verified')
    if (
        chosen['inputs'] != d.meta
        or calibration['inputs'] != d.meta
        or calibration['split'] != 1
        or calibration['rank'] != digest(rank / 'best.npz')
        or chosen['source'] != digest(Path(__file__).with_name('weighted_filter.py'))
    ):
        raise ValueError('Different validation inputs')
    strength = chosen['chosen']['raw']
    scale = calibration['scale']
    panel = get_panel(d, 2)
    net = Forecast(d, panel, rank_root=rank, ranking_only=True)
    links = transitions.load(d, Path('links'))
    opponent = Behavior(d)
    opponent(
        dict(
            hand=tf.ones([1, MAX_SLOTS], tf.int32),
            z=tf.zeros([1, 192]),
            state=tf.ones([1, S], tf.int32),
        )
    )
    folder = Path('fit/opponent')
    meta = load_weights(folder, opponent, d.meta, 'opponent')
    if meta['sha256'] != read_json('val-filter/selection.json')['weights']:
        raise ValueError('Opponent changed')
    likelihood = Likelihood(opponent, d, np.load(folder / 'reference.npy'))
    dest.mkdir(exist_ok=False, parents=True)
    rows = []
    for group in ('primary', 'one'):
        which = include(d, panel, group)
        frames = panel.frames[which]
        match = d.c.games[d.c.games_for_frame[frames], 1]
        hands = sample(d, panel, net, which, scale)
        base = {}
        for source in ('test', 'weight-test'):
            f, values = inspect_forecasts(d, Path(source) / group, 2)
            np.testing.assert_array_equal(f, frames)
            base.update(values)
        for arm, proposal in hands.items():
            trace, _, _ = paths(d, links, frames, proposal, likelihood)
            logits = strength * trace[:, :, :, 0].sum(1, dtype=float)
            pieces = []
            for i in range(0, len(frames), 256):
                sl = slice(i, i + 256)
                evaluate = evaluator(proposal[sl], d.truth(frames[sl]), d.role)
                original = evaluate(np.zeros_like(logits[sl]))
                for metric in ('count_score', 'matched', 'role_brier'):
                    np.testing.assert_allclose(original[metric], base[arm][metric][sl], atol=1e-11)
                pieces.append(evaluate(logits[sl]))
            for metric in ('count_score', 'matched', 'role_brier'):
                score = np.concatenate([item[metric] for item in pieces])
                for ref in (arm, 'history'):
                    prior = base[ref][metric]
                    rows.append(
                        dict(
                            panel=group,
                            arm=arm + '_weighted',
                            reference=ref,
                            metric=metric,
                            positions=len(frames),
                            score=score.mean(),
                            baseline=prior.mean(),
                            **paired(score - prior, match),
                        )
                    )
            print(
                'Verified',
                group,
                arm,
                'and scored',
                len(frames) * DRAWS,
                'weighted hands',
                flush=True,
            )
    write_csv(dest / 'combined.csv', rows)
    save_json(
        dest / 'receipt.json',
        dict(
            strength=strength,
            scale=scale,
            inputs=d.meta,
            rank=calibration['rank'],
            opponent=meta['sha256'],
            source=digest(Path(__file__)),
            same_decks=True,
            old_scores_reproduced=True,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args().out)
