"""Reproduce the previous two-model forecasts on the fixed paired panel."""

import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import tensorflow as tf

from ..network import load_model
from ..recognition.conditioning import validate
from ..recognition.data import Dataset
from ..recognition.family_check import predict
from ..recognition.hands import simulate, STATS
from ..recognition.posterior import Predictor
from ..recognition.worlds import panel, validate_selection
from ..schema import digest, read_json, save_json
from ..studies.benchmark import DRAWS, DRAW_SEED
from ..studies.core import BASE_HASH
from ..studies.forecast import Generator
from ..train import configure


def coins(d, f):
    return np.random.default_rng(DRAW_SEED).random((len(f), DRAWS, int(d.c.points[f, 1].max()) + 1))


def decoder(model, cat):
    cards = model.cards()
    ids = tf.constant(cat.decks[:, :, 0], tf.int32)
    keys = model.list_embeddings(cards, ids, tf.constant(cat.decks[:, :, 1], tf.float32))
    draw = Generator(SimpleNamespace(m=model, ids=ids, keys=keys), cards)
    return SimpleNamespace(base=SimpleNamespace(model=model, catalog=cat, cards=cards), draw=draw)


def original(d, engine, path):
    if digest(path / 'history.npz') != BASE_HASH or d.p.info['encoder_sha256'] != BASE_HASH:
        raise ValueError('Wrong original decoder or cached activations')
    return decoder(load_model(path / 'history.npz', d.c.traits, d.info['vocab']), engine.bank.cat)


def reproduce(previous, out):
    t = time.monotonic()
    d = Dataset(previous / 'features')
    root, f = panel(d, 2)
    reader = Predictor.load(previous / 'fit', previous / 'lists', d.c.traits, d.info['vocab'])
    old = original(d, reader, previous)
    choices = validate(read_json(previous / 'conditioning.json'), reader.signature)
    base = validate_selection(read_json(previous / 'worlds.json'), reader.signature)
    record = read_json(previous / 'exploratory/receipt.json')
    if (
        record['seed'] != DRAW_SEED
        or record['draws'] != DRAWS
        or record['frames'] != digest(root / 'frames.npy')
        or record['signature'] != reader.signature
        or record['count'] != len(f)
        or record['selection'] != digest(previous / 'conditioning.json')
        or record['previous'] != digest(previous / 'transfer/receipt.json')
        or reader.signature['data'] != d.hash
    ):
        raise ValueError('Previous panel or forecast changed')
    u = coins(d, f)
    indices = predict(d, f, reader, choices, base, u)['soft_match']
    print('LISTS', indices.shape, round(time.monotonic() - t, 1), flush=True)
    result = simulate(d, f, old, old.draw, u, indices=indices)
    with (previous / 'exploratory/scores.csv').open() as handle:
        expected = next(
            row
            for row in csv.DictReader(handle)
            if row['turn'] == row['context'] == 'all' and row['arm'] == 'soft_match'
        )
    errors = {k: abs(float(result[k].mean()) - float(expected[k])) for k in STATS}
    if max(errors.values()) > 1.0e-10:
        raise ValueError(f'Prior scores changed {errors}')
    out.mkdir(exist_ok=False, parents=True)
    np.savez(out / 'reference.npz', indices=indices, **result)
    save_json(
        out / 'verified.json',
        dict(
            signature=reader.signature,
            decoder=BASE_HASH,
            previous=digest(previous / 'exploratory/receipt.json'),
            frames=record['frames'],
            draws=DRAWS,
            seed=DRAW_SEED,
            positions=len(f),
            compiled=digest(out / 'reference.npz'),
            seconds=time.monotonic() - t,
            max_absolute_error=max(errors.values()),
            scores={k: float(result[k].mean()) for k in STATS},
        ),
    )
    print('REPRODUCED', len(f), result['matched'].mean(), result['count_score'].mean(), errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=Path(os.environ.get('O', '.')))
    p.add_argument('--out', type=Path, default=Path('reference'))
    args = p.parse_args()
    configure(42)
    reproduce(args.previous, args.out)
