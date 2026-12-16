"""Matched comparisons and an exploratory likelihood update for the fresh decoder."""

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
from patchwork_automaton.belief.studies.forecast import Generator, public_inputs
from patchwork_automaton.belief.studies.joint_eval import JointForecast
from patchwork_automaton.belief.studies.opponent import Behavior
from patchwork_automaton.belief.studies.panels import get_panel
from patchwork_automaton.belief.studies.particle import Likelihood
from patchwork_automaton.belief.studies.scoring import paired
from patchwork_automaton.belief.studies.summaries import inspect_forecasts, write_csv
from weighted_filter import evaluator


def run(dest):
    configure(42)
    d = Inputs()
    choice = read_json('weighted/selection.json')
    if choice['inputs'] != d.meta or choice['source'] != digest(
        Path(__file__).with_name('weighted_filter.py')
    ):
        raise ValueError('Unexpected weighting setup')
    strength = choice['chosen']['raw']
    panel = get_panel(d, 2)
    net = JointForecast(d, panel, Path('fit/joint'), Path('fit/rank-verified'))
    calibration = read_json('weight-val/selection.json')
    if (
        calibration['inputs'] != d.meta
        or calibration['rank'] != net.receipts['rank']['sha256']
        or calibration['split'] != 1
    ):
        raise ValueError('Unexpected hand calibration')
    scale = calibration['scale']
    old = Generator(net.initial, d.cards)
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
        width = int(d.c.events[d.now[frames], 5].max())
        rng = np.random.default_rng(DRAW_SEED)
        proposal = np.zeros((len(frames), DRAWS, MAX_SLOTS), np.int16)
        draws = {
            'joint_rank': proposal,
            'rank': np.zeros_like(proposal),
            'scaled': np.zeros_like(proposal),
        }
        for i in range(0, len(frames), 128):
            cut = slice(i, i + 128)
            ids = which[cut]
            x, extra = public_inputs(d, net.hosts, panel, ids)
            x = net.use_public_context(x, ids)
            _, pred, _ = net.forward(x, extra)
            weight, shift = pred['joint_rank']
            u = rng.random((len(ids), DRAWS, width + 1))
            draw, decks = net.generate.draw(
                x['z'],
                x['index'],
                x['pool'],
                weight,
                shift,
                x['state'][:, 5],
                u,
                tf.constant(False),
            )
            proposal[cut, :, : draw.shape[2]] = draw.numpy()
            base = dict(x, z=x['original_z'])
            deck_logits, extra_shift = net.rank((base, net.initial.forward(base)))
            np.testing.assert_allclose(
                weight.numpy(), tf.nn.softmax(deck_logits).numpy(), atol=1e-10
            )
            for name, alpha in (('rank', 1.0), ('scaled', scale)):
                sample, same = old.draw(
                    base['z'],
                    base['index'],
                    base['pool'],
                    weight,
                    alpha * extra_shift,
                    base['state'][:, 5],
                    u,
                    tf.constant(False),
                )
                np.testing.assert_array_equal(same.numpy(), decks.numpy())
                draws[name][cut, :, : sample.shape[2]] = sample.numpy()
        values = {}
        for source in ('test', 'weight-test', 'joint-test'):
            f, predict = inspect_forecasts(d, Path(source) / group, 2)
            np.testing.assert_array_equal(f, frames)
            values.update(predict)
        for variant, hands in draws.items():
            trace, _, _ = paths(d, links, frames, hands, likelihood)
            logits = strength * trace[:, :, :, 0].sum(1, dtype=float)
            output = []
            for i in range(0, len(frames), 256):
                sl = slice(i, i + 256)
                score = evaluator(hands[sl], d.truth(frames[sl]), d.role)
                original = score(np.zeros_like(logits[sl]))
                for field in ('count_score', 'matched', 'role_brier'):
                    np.testing.assert_allclose(
                        original[field], values[variant][field][sl], atol=1e-11
                    )
                output.append(score(logits[sl]))
            values[variant + '_weighted'] = {
                k: np.concatenate([a[k] for a in output]) for k in output[0]
            }
        for arm, refs in [
            ('joint_rank', ('rank', 'scaled', 'joint')),
            (
                'joint_rank_weighted',
                ('joint_rank', 'history', 'rank', 'scaled', 'rank_weighted', 'scaled_weighted'),
            ),
        ]:
            for ref in refs:
                for field in ('count_score', 'matched', 'role_brier', 'nll', 'top', 'hit', 'brier'):
                    if field not in values[arm]:
                        continue
                    score, baseline = values[arm][field], values[ref][field]
                    diff = paired(score - baseline, match)
                    rows.append(
                        dict(
                            panel=group,
                            positions=len(match),
                            arm=arm,
                            reference=ref,
                            metric=field,
                            score=score.mean(),
                            baseline=baseline.mean(),
                            **diff,
                        )
                    )
                    if field in ('matched', 'count_score') and ref in (
                        'rank_weighted',
                        'scaled_weighted',
                    ):
                        print(
                            group,
                            arm,
                            ref,
                            field,
                            *[
                                round(x, 7)
                                for x in (
                                    score.mean(),
                                    baseline.mean(),
                                    diff['delta'],
                                    diff['low'],
                                    diff['high'],
                                )
                            ],
                            flush=True,
                        )
        write_csv(dest / 'joint-check.csv', rows)
    save_json(
        dest / 'receipt.json',
        dict(
            strength=strength,
            inputs=d.meta,
            checkpoints={k: v['sha256'] for k, v in net.receipts.items()},
            opponent=meta['sha256'],
            source=digest(Path(__file__)),
            unweighted_reproduced=True,
            same_decks=True,
            scale=scale,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args().out)
