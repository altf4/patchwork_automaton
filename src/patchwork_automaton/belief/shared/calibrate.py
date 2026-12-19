"""Fit catalogue blends and complete-list sampling weights on validation only."""

import argparse
from pathlib import Path
import time

import numpy as np

from ..recognition.answers import Answers
from ..recognition.calibrate import optimum
from ..recognition.cohort import boundaries
from ..recognition.conditioning import GRID, GROUPS, choose, evidence, losses, validate
from ..recognition.data import Dataset
from ..recognition.posterior import BINS, MODES, labels_for, setting
from ..recognition.worlds import LIMIT, panel
from ..schema import digest, read_json, save_json
from ..train import configure
from .predict import JointPredictor, frame_inputs


def pool(terms, counts):
    """Same 150-observation regularizer as the separate reader."""
    part = terms.reshape(3, -1, 2, 2)
    total = part.sum(1)
    avg = total / np.maximum(1, counts.reshape(3, -1).sum(1))[:, None, None]
    avg = np.where((total[:, :, 1] > 0)[:, :, None], avg, total.sum(0) / max(1, counts.sum()))
    return optimum((part + 150 * avg[:, None, :, :]).reshape(-1, 2, 2))


def checked(path, signature):
    result = read_json(path)
    supported = {digest(Path(__file__))}
    if 'end_steps' in result and 'decision_frames' not in result:
        # The original boundary-only recipe and bundle are still supported.
        supported.add('9f211af69757d5d619de7903e99f19184a34927d224713e1c8388ce8374df0c0')
    if result['smoke'] or result['source_fit'] not in supported:
        raise ValueError('A full validation calibration is required')
    samples = validate(result, signature)
    table = {}
    for key in MODES:
        row = result['settings'][key]
        w = pool(np.asarray(row['terms']), np.asarray(row['ends']))
        if (
            not np.allclose(w, row['weights'], atol=1.0e-10, rtol=1.0e-10)
            or sum(row['counts']) != result['positions']
            or not np.isfinite(w).all()
        ):
            raise ValueError('Invalid calibration')
        table[key] = (w, np.array(samples[key]['soft']))
    return table


def fit(d, reader, out, smoke=0, batch=192):
    from ..recognition import conditioning

    if (
        reader.signature['data'] != d.hash
        or reader.signature['era'] != 'all'
        or reader.meta['options']['smoke']
    ):
        raise ValueError('Wrong checkpoint or split')
    start = time.monotonic()
    target = reader.space.target(d)
    if hasattr(d, 'decision_panel'):
        val = d.validation(d.c.splits[1])
        folder, hand = d.decision_panel(1)
        # The complete-list mixture has no definition on abstentions. Keep
        # them in the deck panel and count them separately, without using a
        # target or replacing a failed match with an easier prefix.
        available = np.fromiter(
            (
                bool(
                    len(
                        reader.bank.cat.compatible(
                            int(d.p.size[f]), tuple(sorted(int(c) for c in d.p.public[f] if c >= 4))
                        )[0]
                    )
                )
                for f in hand
            ),
            bool,
        )
        abstentions = int((~available).sum())
        hand = hand[available]
        np.save(folder / 'supported.npy', hand)
        print('CALIBRATION COVERAGE', len(hand), abstentions, flush=True)
    else:
        val = boundaries(d, d.c.splits[1])
        folder, hand = panel(d, 1)
    if smoke:
        rng = np.random.default_rng(42)
        val = np.sort(rng.choice(val, smoke, replace=False))
        hand = hand[:smoke]
    if not np.all(d.split[d.game[np.r_[val, hand]]] == 1):
        raise ValueError('Validation only')
    terms = {mode: np.zeros((GROUPS, 2, 2)) for mode in MODES}
    ends = {mode: np.zeros(GROUPS, np.int64) for mode in MODES}
    sums = {mode: np.zeros((GROUPS, len(GRID))) for mode in MODES}
    counts = {mode: np.zeros(GROUPS, np.int64) for mode in MODES}
    for kind, frames in [('deck', val), ('worlds', hand)]:
        for lo in range(0, len(frames), batch):
            f = frames[lo : lo + batch]
            public = frame_inputs(d, f)
            shown = d.p.public[f]
            truth = Answers(d, f, reader.space, target, history=False)
            for mode in MODES:
                x = setting(public, mode)
                output = reader.read(x, shown)
                group = labels_for(x)
                if kind == 'deck':
                    valid = output.compatible
                    coeff = truth.mixture(output.prior, output.neural)
                    coeff[truth.family < 0, 1, :] = 0.0
                    np.add.at(terms[mode], group[valid], coeff[valid])
                    np.add.at(ends[mode], group[valid], 1)
                else:
                    for j, extra in enumerate(x['extra']):
                        entry = evidence(
                            reader.bank, extra, shown[j], output.neural, output.prior, j
                        )
                        v = losses(
                            reader.bank, entry, truth.tokens[j], int(extra[0]), truth.count[j]
                        )
                        sums[mode][group[j]] += v
                        counts[mode][group[j]] += 1
            if (lo // batch) % 48 == 0:
                print(
                    kind,
                    lo + len(f),
                    'of',
                    len(frames),
                    'seconds',
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    settings = {}
    for mode in MODES:
        weights = pool(terms[mode], ends[mode])
        chosen = choose(sums[mode], counts[mode])
        settings[mode] = dict(
            terms=terms[mode].tolist(),
            ends=ends[mode].tolist(),
            weights=weights.tolist(),
            counts=counts[mode].tolist(),
            sums=sums[mode].tolist(),
            chosen=chosen,
        )
        print(mode, 'game one', weights[:6, 0].round(3).tolist(), chosen['soft'][:6])
    save_json(
        out,
        dict(
            signature=reader.signature,
            split=1,
            smoke=smoke,
            positions=len(hand),
            **(
                dict(abstentions=abstentions, supported=digest(folder / 'supported.npy'))
                if hasattr(d, 'decision_panel')
                else {}
            ),
            **(
                {'decision_frames': len(val)}
                if hasattr(d, 'decision_panel')
                else {'end_steps': len(val)}
            ),
            frames=digest(folder / 'frames.npy'),
            grid=GRID.tolist(),
            source=digest(Path(conditioning.__file__)),
            source_fit=digest(Path(__file__)),
            settings=settings,
            limit=LIMIT,
            bins=list(BINS),
            seconds=time.monotonic() - start,
        ),
    )
    if not smoke:
        checked(out, reader.signature)
    print('CALIBRATED', len(val), len(hand), round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--out', type=Path, default=Path('calibration.json'))
    p.add_argument('--smoke', type=int, default=0)
    args = p.parse_args()
    if args.smoke:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_tensor_float_32_execution(False)
    else:
        configure(42)
    dataset = Dataset(args.features)
    engine = JointPredictor.load(args.fit, args.bank, dataset.c.traits, dataset.info['vocab'])
    fit(dataset, engine, args.out, args.smoke)
