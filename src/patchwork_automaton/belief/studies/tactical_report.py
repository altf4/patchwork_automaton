"""Held roles and future public exposures. Only aggregate probabilities leave the host."""

from pathlib import Path
import argparse

import numpy as np

from ..schema import S, read_json, digest
from .core import Inputs, ROLE_NAMES, TASKS
from .role_reference import groups
from .scoring import paired
from .summaries import read_npz, write_csv


def discrimination(predicted, truth):
    """Area under the ROC curve with ties receiving half credit."""
    _, group = np.unique(predicted, return_inverse=True)
    present = np.bincount(group, weights=truth)
    absent = np.bincount(group, weights=1.0 - truth)
    if not present.sum() or not absent.sum():
        return None
    return float(present @ (absent.cumsum() - 0.5 * absent) / present.sum() / absent.sum())


def calibration(probs, labels):
    rows = []
    for lo, hi in zip(
        [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
        [0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01],
    ):
        mask = (probs >= lo) & (probs < hi)
        if mask.any():
            rows.append(
                dict(
                    lower=lo,
                    upper=min(1.0, hi),
                    n=int(mask.sum()),
                    rate=float(labels[mask].mean()),
                    predicted=float(probs[mask].mean()),
                )
            )
    return rows


def run(args):
    d = Inputs()
    meta = read_json(args.reference / 'receipt.json')
    if meta['inputs'] != d.meta or digest(args.reference / 'rates.npz') != meta['hash']:
        raise ValueError('Mismatched training rates')
    base = read_npz(args.reference / 'rates.npz')
    absolute = []
    comparisons = []
    bins = []
    args.out.mkdir(parents=True, exist_ok=False)
    for panel in args.panels:
        folder = args.forecasts / panel
        f = np.load(folder / 'frames.npy')
        role = read_npz(folder / 'roles.npz')
        assert np.all(d.split[f] == 2)
        group = groups(d.c.events[d.now[f], :S])
        match = d.c.games[d.c.games_for_frame[f], 1]
        probe = None
        if args.probe:
            info = read_json(args.probe / 'receipt.json')
            receipt = info['panels'][panel]
            path = args.probe / (panel + '.npz')
            if (
                info['inputs'] != d.meta
                or info['split'] != 2
                or receipt['file'] != digest(path)
                or receipt['frames'] != digest(folder / 'frames.npy')
            ):
                raise ValueError('Mismatched readout')
            probe = read_npz(path)
        joint = None
        if args.joint:
            np.testing.assert_array_equal(f, np.load(args.joint / panel / 'frames.npy'))
            joint = read_npz(args.joint / panel / 'roles.npz')
            for k in ('current', 'future', 'complete'):
                np.testing.assert_array_equal(joint[k], role[k])
        for j, task in enumerate(('current', 'future')):
            keep = role['complete'] if j else np.ones(len(f), bool)
            truth = role[task][keep].astype(float)
            code = np.unique(match[keep], return_inverse=True)[1]
            preds = {
                'prior': np.broadcast_to(base['prior'][j], truth.shape),
                'public_bins': base['by_group'][group[keep], j],
                'tactical_direct': role['p_' + task][keep].astype(float),
            }
            if joint is not None:
                preds['joint_direct'] = joint['p_' + task][keep].astype(float)
            if probe is not None:
                preds['linear_readout'] = probe['p_' + task][keep].astype(float)
            sampling = []
            if panel != 'full' and task == 'current':
                sampling = ['history', 'tactical', 'rank', 'rank_only']
                if joint is not None:
                    sampling += ['joint', 'joint_rank']
                for arm in sampling:
                    p = read_npz(
                        (args.joint / panel if arm.startswith('joint') else folder) / (arm + '.npz')
                    )
                    preds[arm] = np.stack([p[name + '_p'][keep] for name in TASKS], axis=1)
            errors = {}
            for arm, probs in preds.items():
                if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1.00002).any():
                    raise ValueError(arm)
                probs = probs.clip(0.0, 1.0)
                errors[arm] = (probs - truth[:, : probs.shape[1]]) ** 2
                if arm in sampling:
                    errors[arm + '_corrected'] = errors[arm] - probs * (1.0 - probs) / 63.0
                for k, name in enumerate(ROLE_NAMES[: probs.shape[1]]):
                    y, p = truth[:, k], probs[:, k]
                    info = dict(panel=panel, task=task, arm=arm, role=name)
                    row = dict(
                        **info,
                        positions=len(y),
                        positives=int(y.sum()),
                        rate=float(y.mean()),
                        predicted=float(p.mean()),
                        brier=float(errors[arm][:, k].mean()),
                        auc=discrimination(p, y),
                    )
                    if arm in sampling:
                        row['corrected_brier'] = float(errors[arm + '_corrected'][:, k].mean())
                    absolute.append(row)
                    if k < len(TASKS) and panel != 'one':
                        for item in calibration(p, y):
                            bins.append(dict(**info, **item))
                absolute.append(
                    dict(
                        panel=panel,
                        task=task,
                        arm=arm,
                        role='macro',
                        positions=len(truth),
                        rate=float(truth[:, :4].mean()),
                        predicted=float(probs[:, :4].mean()),
                        brier=float(errors[arm][:, :4].mean()),
                        corrected_brier=float(errors[arm + '_corrected'].mean())
                        if arm in sampling
                        else None,
                    )
                )
            for arm in (
                'tactical_direct',
                'joint_direct',
                'tactical_corrected',
                'rank_only_corrected',
            ):
                for ref in (
                    'public_bins',
                    'history_corrected',
                    'tactical_direct',
                    'linear_readout',
                ):
                    if arm not in errors or ref not in errors or arm == ref:
                        continue
                    a, b = errors[arm][:, :4], errors[ref][:, :4]
                    for k, name in enumerate([*TASKS, 'macro']):
                        diff = (a - b).mean(1) if name == 'macro' else a[:, k] - b[:, k]
                        row = dict(
                            panel=panel,
                            task=task,
                            role=name,
                            arm=arm,
                            reference=ref,
                            metric='brier',
                            **paired(diff, code, indexed=True),
                        )
                        comparisons.append(row)
            print(
                panel,
                task,
                len(truth),
                {k: round(float(v[:, :4].mean()), 7) for k, v in errors.items()},
                flush=True,
            )
    write_csv(args.out / 'roles.csv', absolute)
    write_csv(args.out / 'role-contrasts.csv', comparisons)
    write_csv(args.out / 'reliability.csv', bins)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecasts', type=Path, default=Path('test'))
    p.add_argument('--reference', type=Path, default=Path('role-reference'))
    p.add_argument('--panels', nargs='+', default=['primary', 'one', 'full'])
    p.add_argument('--probe', type=Path)
    p.add_argument('--joint', type=Path)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
