"""Verify recorded selections, then export curves without any examples or labels."""

import argparse
from pathlib import Path

import numpy as np

from ..schema import digest, read_json
from .core import BASE_HASH, PARTITION
from .summaries import write_csv


def flatten(prefix, values):
    out = {}
    for key, value in values.items():
        if isinstance(value, dict):
            out.update(flatten(prefix + key + '_', value))
        else:
            out[prefix + key] = value
    return out


def export(folder, out):
    curves = []
    trials = []
    for name in (
        'control',
        'hard',
        'rank-verified',
        'attention',
        'tactical',
        'opponent',
        'probe',
        'slots',
        'joint',
    ):
        aim = folder / name
        protocol = read_json(aim / 'protocol.json')
        result = read_json(aim / 'result.json')
        selection = read_json(aim / 'best.json')
        epochs = read_json(aim / 'epochs.json')
        if (
            protocol['inputs']['encoder'] != BASE_HASH
            or protocol['inputs']['split'] != PARTITION
            or protocol['seed'] != 42
        ):
            raise ValueError('Unexpected provenance')
        if protocol['options']['smoke'] or protocol['inputs'] != selection['inputs']:
            raise ValueError('Invalid study')
        if digest(aim / 'best.npz') != result['hash'] or result['hash'] != selection['sha256']:
            raise ValueError('Incorrect checkpoint')
        trained = [r for r in epochs if r['epoch'] > 0]
        best = min(trained, key=lambda r: r['score'])
        if best['epoch'] != result['selected'] or result['selected'] != selection['epoch']:
            raise ValueError('Incorrect selection')
        np.testing.assert_allclose(
            best['score'], [result['reloaded'], result['validation']], rtol=1e-5, atol=1e-6
        )
        trials.append(
            dict(
                arm=result['arm'],
                folder=name,
                epochs=len(trained),
                params=protocol['params'],
                criterion=protocol['candidate_selection'],
                seed=protocol['seed'],
                **{k: v for k, v in result.items() if k != 'arm'},
            )
        )
        for row in epochs:
            data = flatten('', row)
            data.update(arm=result['arm'], selected=row['epoch'] == result['selected'])
            curves.append(dict(arm=data.pop('arm'), **data))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'checkpoints.csv', trials)
    write_csv(out / 'epochs.csv', curves)
    print('Verified', len(trials), 'checkpoint selections and', len(curves), 'curve measurements.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    export(args.fit, args.out)
