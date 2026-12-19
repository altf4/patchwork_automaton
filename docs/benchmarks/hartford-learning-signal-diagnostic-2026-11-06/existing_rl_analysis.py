"""Read-only fitting/holdout analysis of the completed native PPO replays.

This adds no games, gradient computations, model updates or production writes.
The existing control-reproduction warnings remain part of every result.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPECTED_SOURCE_SHA256 = 'c7d3adb39d703d305e88fa7bb655e8448a286303f4b877d62bdab8c8eb0b8ca3'
BOOTSTRAP_SEED = 762611061000
RESAMPLES = 4000
CHOICE_METRICS = ('unclipped_advantage_gain', 'clipped_advantage_gain',
                  'clipping_penalty', 'raw_return_gain', 'entropy', 'kl')
METRICS = CHOICE_METRICS + ('value_mse',)


def paired_rows(before, after):
    """Match attempted games, retaining original per-metric denominators."""
    first = {row['index']: row for row in before}
    second = {row['index']: row for row in after}
    if not first or len(first) != len(before) or len(second) != len(after) or first.keys() != second.keys():
        raise ValueError('Before/after attempted-game identities differ or duplicate')
    result = []
    for index in sorted(first):
        a, b = first[index], second[index]
        if a['seed'] != b['seed']:
            raise ValueError('Before/after game seed differs')
        for denominator in ('choices', 'value_samples'):
            if a[denominator] != b[denominator] or a[denominator] < 0:
                raise ValueError('Before/after metric denominator changed')
        for key in METRICS:
            if not np.isfinite([a[key], b[key]]).all():
                raise ValueError('Nonfinite metric numerator')
        result.append((a, b))
    return result


def partition_change(before, after, *, seed=BOOTSTRAP_SEED, resamples=RESAMPLES):
    """Bootstrap complete attempted games, using a paired ratio of sums."""
    if resamples < 2:
        raise ValueError('At least two bootstrap resamples required')
    pairs = paired_rows(before['games'], after['games'])
    if before['attempted_games'] != len(pairs) or after['attempted_games'] != len(pairs):
        raise ValueError('Attempted-game aggregate differs')
    denominators = np.asarray([[a['choices'], a['value_samples']] for a, _ in pairs], np.float64)
    if np.any(denominators.sum(axis=0) <= 0):
        raise ValueError('No eligible metric samples')
    first = np.asarray([[a[key] for key in METRICS] for a, _ in pairs], np.float64)
    second = np.asarray([[b[key] for key in METRICS] for _, b in pairs], np.float64)
    metric_denominator = np.asarray([0] * len(CHOICE_METRICS) + [1])
    total = denominators.sum(axis=0)[metric_denominator]
    a_mean, b_mean = first.sum(axis=0) / total, second.sum(axis=0) / total
    for i, key in enumerate(METRICS):
        if not np.isclose(a_mean[i], before[key], rtol=1e-10, atol=1e-12):
            raise ValueError('Before aggregate differs: ' + key)
        if not np.isclose(b_mean[i], after[key], rtol=1e-10, atol=1e-12):
            raise ValueError('After aggregate differs: ' + key)
    if int(denominators[:, 0].sum()) != before['choices'] or int(denominators[:, 1].sum()) != before['value_samples']:
        raise ValueError('Published sample aggregate differs')
    if (after['choices'], after['value_samples']) != (before['choices'], before['value_samples']):
        raise ValueError('After sample aggregate differs')
    rng = np.random.default_rng(seed)
    delta = second - first
    bootstrap = []
    for start in range(0, resamples, 100):
        indices = rng.integers(0, len(pairs), size=(min(100, resamples - start), len(pairs)))
        denom = denominators[indices].sum(axis=1)[:, metric_denominator]
        if np.any(denom <= 0):
            raise ValueError('Bootstrap replicate contains no eligible samples')
        bootstrap.append(delta[indices].sum(axis=1) / denom)
    bootstrap = np.concatenate(bootstrap)
    interval = np.quantile(bootstrap, [.025, .975], axis=0)
    return dict(attempted_games=len(pairs), choices=before['choices'], value_samples=before['value_samples'],
                resamples=resamples, seed=seed,
                interval_method='Nominal paired whole-attempted-game percentile bootstrap, ratio of sums',
                metrics={key: dict(before=float(a_mean[i]), after=float(b_mean[i]),
                                   change=float(b_mean[i] - a_mean[i]), ci95=interval[:, i].tolist(),
                                   denominator='value_samples' if key == 'value_mse' else 'choices')
                         for i, key in enumerate(METRICS)})


def analyze(source, source_hash):
    if not source.get('passed') or source.get('disposable_ppo_updates') != 4:
        raise ValueError('Expected the completed four-branch entropy diagnostic')
    if source.get('new_games') != 0 or source.get('production_updates') != 0:
        raise ValueError('Unexpected production work in source diagnostic')
    panels = {}
    for i, panel_name in enumerate(('round-0009', 'round-0010')):
        panel = source['panels'][panel_name]
        rows = {}
        for j, coefficient in enumerate(('entropy-0.01', 'entropy-0')):
            branch = panel['branches'][coefficient]
            row = dict(entropy_weight=branch['entropy_weight'],
                       accepted_steps=branch['update']['accepted_steps'],
                       rejected_epochs=branch['update']['rejected_epochs'],
                       control_reproduction=branch['control_reproduction'],
                       dataset=panel['dataset'])
            for k, partition in enumerate(('training', 'holdout')):
                data = branch[partition]
                row[partition] = partition_change(data['before'], data['after'],
                    seed=BOOTSTRAP_SEED + 100 * i + 10 * j + k)
            rows[coefficient] = row
        panels[panel_name] = rows
    return dict(schema=1, source_sha256=source_hash, status='complete',
                new_games=0, new_model_updates=0, panels=panels,
                scope='Independent reanalysis of existing disposable native PPO updates; no new update or gameplay.',
                warnings=[
                    'The coefficient 0.01 replays did not reproduce the committed production models within recorded tolerances; these results describe the disposable replays.',
                    'Training intervals are descriptive conditional on models fitted using those games, not an independent out-of-sample generalization test.',
                    'Holdout intervals are nominal pointwise game-resampling intervals for fixed checkpoints, not training-seed uncertainty or simultaneous coverage.',
                    'Rounds 9 and 10 are consecutive correlated panels from one run.',
                    'Negative clipped surrogate gain alone is not reward regression; the clipping penalty is separately reported.',
                    'These are local importance-weighted proxies on retained sampled actions, not changes in playing win rate.',
                    'The real-rollout states/checkpoints differ from the teacher positive control; gradient or loss magnitudes are not directly comparable.',
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = args.input.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_SOURCE_SHA256:
        raise ValueError('Completed source diagnostic changed')
    result = analyze(json.loads(payload), digest)
    result['analysis_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rendered = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if args.output.exists():
        if args.output.read_bytes() != rendered:
            raise ValueError('Refusing to overwrite changed analysis')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            stream.write(rendered)
    print(json.dumps(dict(status='verified' if args.output.exists() else 'created', output=str(args.output),
                          new_games=0, new_model_updates=0)))


if __name__ == '__main__':
    main()
