"""Validation-only trajectory on a fixed subset with the previous sampling calibration."""

import argparse
from pathlib import Path
import os
import time

import numpy as np

from ..recognition.conditioning import validate
from ..recognition.data import Dataset
from ..recognition.family_check import predict
from ..recognition.hands import STATS, simulate
from ..recognition.posterior import Predictor
from ..recognition.worlds import panel, validate_selection
from ..schema import digest, read_json, save_json
from ..studies.benchmark import DRAWS, DRAW_SEED
from ..train import configure
from .hands import infer, sample_score, sampled_list_score
from .model import load
from .predict import JointPredictor
from .reference import coins, decoder, original


def summary(row):
    return {k: float(row[k].mean()) for k in STATS}


def track(previous, folder, out, epochs):
    configure(42)
    t = time.monotonic()
    d = Dataset(previous / 'features')
    root, all_frames = panel(d, 1)
    subset = np.sort(np.random.default_rng(842).choice(len(all_frames), 2048, replace=False))
    f = all_frames[subset]
    u = coins(d, all_frames)[subset]
    if np.any(d.split[d.game[f]] != 1):
        raise ValueError('Validation only')
    reader = Predictor.load(previous / 'fit', previous / 'lists', d.c.traits, d.info['vocab'])
    choices = validate(read_json(previous / 'conditioning.json'), reader.signature)
    info = dict(
        fixed=reader.signature,
        corrections=digest(previous / 'conditioning.json'),
        positions=len(f),
        subset_seed=842,
        frames=digest(root / 'frames.npy'),
        split=1,
        seed=DRAW_SEED,
        draws=DRAWS,
        source=digest(Path(__file__)),
    )
    if out.is_file():
        records = read_json(out)
        if records['inputs'] != info:
            raise ValueError('Different tracking recipe')
    else:
        prior = validate_selection(read_json(previous / 'worlds.json'), reader.signature)
        old = original(d, reader, previous)
        before = predict(d, f, reader, choices, prior, u)['soft_match']
        baseline = simulate(d, f, old, old.draw, u, indices=before)
        uniform = simulate(d, f, old, old.draw, u, decks=d.c.decks_dense[d.game[f]], neutral=True)
        with np.load(root / 'random.npz') as saved:
            random = summary({k: saved[k][subset] for k in STATS})
        records = dict(
            inputs=info,
            reference=summary(baseline),
            uniform=summary(uniform),
            random=random,
            epochs={},
        )
        save_json(out, records)
        print('ORIGINAL', records['reference']['matched'], 'RANDOM', random['matched'], flush=True)
    for epoch in epochs:
        path = folder / f'{epoch:02d}'
        _, net, meta = load(path, d.c.traits, d.info['vocab'])
        if (
            meta['space'] != reader.signature['space']
            or meta['epoch'] != epoch
            or meta['inputs'] != d.hash
        ):
            raise ValueError('Wrong tracking checkpoint')
        reader2 = JointPredictor(reader.space, net, meta, reader.bank)
        model = decoder(net, reader.bank.cat)
        z, indices = infer(d, f, reader2, np.asarray(choices['match']['soft']), u)
        active = sample_score(d, f, model, z, u, indices)
        supplied = sample_score(d, f, model, z, u)
        decks = sampled_list_score(d, f, reader.bank, indices)
        entry = dict(
            weights=meta['weights'],
            closed=summary(active),
            given=summary(supplied),
            sampled_deck=float(decks[:, 0].mean()),
            sampled_exact=float(decks[:, 1].mean()),
        )
        if str(epoch) in records['epochs'] and records['epochs'][str(epoch)] != entry:
            raise ValueError('Different repeated validation forecasts')
        records['epochs'][str(epoch)] = entry
        save_json(out, records)
        print(
            'VAL',
            epoch,
            'closed',
            entry['closed']['matched'],
            'score',
            entry['closed']['count_score'],
            'given',
            entry['given']['matched'],
            'seconds',
            round(time.monotonic() - t, 1),
            flush=True,
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=Path(os.environ.get('O', '.')))
    p.add_argument('--folder', type=Path, default=Path('milestones'))
    p.add_argument('--out', type=Path, default=Path('trajectory.json'))
    p.add_argument('epochs', nargs='+', type=int)
    args = p.parse_args()
    track(args.previous, args.folder, args.out, args.epochs)
