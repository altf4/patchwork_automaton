"""Render the saved learning-signal diagnostic; no model or game execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np


VERSION = 'hartford-learning-signal-report-v1'
BRANCHES = (
    'ce', 'ratio_unclipped', 'ratio_clipped', 'ratio_clipped_guarded',
    'ratio_clipped_guarded_entropy',
)
LABELS = {
    'ce': 'Cross-entropy', 'ratio_unclipped': 'Unclipped ratio',
    'ratio_clipped': 'Clipped ratio', 'ratio_clipped_guarded': 'Clipped + KL guards',
    'ratio_clipped_guarded_entropy': 'Clipped + guards + entropy',
}
COLORS = dict(zip(BRANCHES, ('#2563eb', '#e67e22', '#16a34a', '#9333ea', '#be123c')))
BOOTSTRAP_SEED = 792611060000
BOOTSTRAP_RESAMPLES = 4000
METRICS = ('cross_entropy', 'accuracy', 'teacher_probability', 'mean_kl',
           'max_state_kl', 'clip_fraction', 'entropy', 'ratio_mean',
           'positive_advantage_flat', 'clipped_surrogate', 'unclipped_surrogate')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def retain(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Refusing to replace a changed report artifact: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite(item)
    elif isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite saved diagnostic field')


def game_rows(summary):
    rows = sorted(summary['games'], key=lambda row: row['index'])
    require(len(rows) == 400 and len({r['index'] for r in rows}) == 400
            and len({r['seed'] for r in rows}) == 400, 'Expected 400 distinct whole-game blocks')
    require(all(type(r['samples']) is int and r['samples'] > 0 for r in rows), 'Invalid game denominator')
    total = sum(r['samples'] for r in rows)
    require(total == summary['samples'], 'Game and overall choice denominators differ')
    for overall, field in (('cross_entropy', 'cross_entropy_sum'), ('accuracy', 'accuracy_sum'),
                           ('teacher_probability', 'teacher_probability_sum'),
                           ('mean_kl', 'kl_sum'), ('entropy', 'entropy_sum')):
        require(math.isclose(sum(r[field] for r in rows) / total, summary[overall],
                             rel_tol=3e-6, abs_tol=3e-7), 'Game aggregates differ: ' + overall)
    return rows


def validate(result):
    finite(result)
    require(result.get('schema') == 1 and result.get('passed') is True,
            'The diagnostic must have passed before reporting')
    require(result.get('new_games') == result.get('production_updates') == 0,
            'Expected zero new games and zero production updates')
    require(set(result['branches']) == set(BRANCHES), 'The fixed five branches are required')
    identities = {}
    original_proof = None
    for name in BRANCHES:
        branch = result['branches'][name]
        require(branch['name'] == name and branch['critic_exact'] is True,
                'Branch identity or unchanged critic proof differs')
        proof = branch['initial_proof']
        require(proof['all_original_arrays_exact'] is True and proof['restored_before_tracing'] is True,
                'Original model, optimizers and RNG must be restored before tracing')
        selected_proof = {k: proof[k] for k in ('original_checkpoint_hashes', 'model_sha256',
            'actor_adam_sha256', 'critic_adam_sha256', 'rng_state', 'actor_iterations', 'critic_iterations',
            'actor_weights_sha256', 'critic_weights_sha256', 'saved_actor_learning_rate', 'epoch_learning_rate')}
        require(original_proof is None or selected_proof == original_proof, 'Branch initial states differ')
        original_proof = selected_proof
        require(branch['epochs_requested'] == 2 and branch['batch_size'] == 512
                and branch['entropy_weight'] == (.01 if name.endswith('_entropy') else 0.)
                and branch['guarded'] == ('guarded' in name) and branch['critic_updated'] is False,
                'Branch protocol differs')
        require(branch['accepted_steps'] >= 0 and branch['rejected_epoch_attempts'] >= 0,
                'Invalid optimizer accounting')
        require(branch['final_actor_iterations'] == proof['actor_iterations'] + branch['accepted_steps']
                and branch['final_critic_iterations'] == proof['critic_iterations'], 'Optimizer counter continuity differs')
        for moment in ('initial', 'final'):
            for partition, count in (('training', 136725), ('validation', 130925)):
                summary = branch[moment][partition]
                require(summary['samples'] == count and all(k in summary for k in METRICS),
                        'Fixed sample count or measurements differ: ' + name)
                rows = game_rows(summary)
                ids = [(r['index'], r['seed'], r['samples']) for r in rows]
                if partition in identities:
                    require(ids == identities[partition], 'Branches use different game identities or denominators')
                else:
                    identities[partition] = ids
        for point in branch['checkpoints']:
            require(point['state'] in ('tentative', 'accepted', 'restored'), 'Unknown checkpoint disposition')
            require(0 <= point['accepted_steps'] <= point['attempted_steps'], 'Checkpoint step accounting differs')
            require(all(k in point for k in ('epoch', 'attempt', 'epoch_step', 'training', 'validation')),
                    'Incomplete checkpoint identity')
    require(not ({r[0] for r in identities['training']} & {r[0] for r in identities['validation']}),
            'Training and held-out games overlap')
    require(not ({r[1] for r in identities['training']} & {r[1] for r in identities['validation']}),
            'Training and held-out seeds overlap')
    parity = result['parity']
    require(parity['passed'] is True and parity['critic_exact'] is True
            and parity['disposable_parity_steps'] == 3 and all(parity['step_matched'].values()),
            'Initial gradient and optimizer parity must pass')


def paired_ce(reference, treatment, draws, seed):
    before, after = game_rows(reference), game_rows(treatment)
    require([(r['index'], r['seed'], r['samples']) for r in before]
            == [(r['index'], r['seed'], r['samples']) for r in after], 'Paired blocks differ')
    counts = np.asarray([r['samples'] for r in before], dtype=np.float64)
    differences = np.asarray([b['cross_entropy_sum'] - a['cross_entropy_sum']
                              for a, b in zip(before, after)], dtype=np.float64)
    estimates = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(difference=float(differences.sum() / counts.sum()),
                ci95=np.quantile(estimates, [.025, .975]).tolist(), games=400,
                choices=int(counts.sum()), resamples=BOOTSTRAP_RESAMPLES, seed=seed,
                direction='branch minus cross-entropy final held-out CE; negative favors the branch',
                method='Paired whole-game percentile bootstrap of the choice-weighted ratio of sums; nominal pointwise 95%')


def geometries(value, path='parity'):
    if isinstance(value, dict):
        if {'norm_a', 'norm_b', 'delta_norm', 'relative_delta', 'max_abs', 'cosine'} <= set(value):
            yield path, value
        else:
            for key, item in value.items():
                yield from geometries(item, path + '/' + key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from geometries(item, path + '/' + str(i))


def parity_flags(value, path='parity'):
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, bool):
                yield path + '/' + key, item
            elif isinstance(item, (dict, list)):
                yield from parity_flags(item, path + '/' + key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from parity_flags(item, path + '/' + str(i))


def plot(root, result, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt'] = VERSION
    figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    settings = [('training', 'cross_entropy', 'Training teacher cross-entropy', 'Nats'),
                ('validation', 'cross_entropy', 'Held-out teacher cross-entropy', 'Nats'),
                ('validation', 'teacher_probability', 'Held-out teacher-action probability', 'Probability'),
                ('validation', 'entropy', 'Held-out action entropy', 'Nats')]
    for ax, (partition, metric, title, ylabel) in zip(axes.flat, settings):
        for name in BRANCHES:
            branch = result['branches'][name]
            points = [dict(state='initial', **branch['initial'])] + branch['checkpoints']
            xx = [max(0., p[partition]['mean_kl']) for p in points]
            yy = [p[partition][metric] for p in points]
            ax.plot(xx, yy, '-', linewidth=1.1, alpha=.7, color=COLORS[name], label=LABELS[name])
            for x, y, point in zip(xx, yy, points):
                state = point['state']
                if state == 'restored':
                    ax.scatter([x], [y], s=28, marker='x', color=COLORS[name], linewidths=.8)
                else:
                    ax.scatter([x], [y], s=28, marker='o',
                               facecolors='none' if state == 'tentative' else COLORS[name],
                               edgecolors=COLORS[name], linewidths=.8)
            end = branch['final'][partition]
            ax.scatter([max(0., end['mean_kl'])], [end[metric]], marker='*', s=140,
                       color=COLORS[name], edgecolors='white', linewidths=.6, zorder=5)
        ax.set(title=title, xlabel='Exact mean policy KL from frozen initial actor', ylabel=ylabel)
        ax.set_xscale('symlog', linthresh=.001)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle('Known-signal diagnostic · same inherited actor/Adam · fixed two-epoch budget\n'
                    'Open circles: tentative within-epoch states; filled: accepted; ×: restored; stars: final', fontsize=13)
    for extension in ('png', 'svg'):
        figure.savefig(root / ('learning-vs-kl.' + extension), dpi=150, bbox_inches='tight',
                       metadata={'Software': VERSION} if extension == 'png' else {'Date': None, 'Creator': VERSION})
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
    y = np.arange(len(BRANCHES))
    labels = [LABELS[n] for n in BRANCHES]
    for ax, key, title in ((axes[0], 'accepted_steps', 'Accepted actor optimizer steps'),
                            (axes[1], 'rejected_epoch_attempts', 'Rejected epoch attempts')):
        values = [result['branches'][n][key] for n in BRANCHES]
        ax.barh(y, values, color=[COLORS[n] for n in BRANCHES])
        ax.set(yticks=y, yticklabels=labels if ax is axes[0] else [''] * len(y), title=title)
        for i, v in enumerate(values):
            ax.annotate(str(v), (v, i), xytext=(4, 0), textcoords='offset points', va='center', fontsize=9)
        ax.margins(x=.2); ax.invert_yaxis(); ax.grid(axis='x', alpha=.2)
    for i, name in enumerate(BRANCHES[1:]):
        row = comparisons[name]
        low, high = row['ci95']
        axes[2].plot([low, high], [i, i], color=COLORS[name], linewidth=2)
        axes[2].scatter([row['difference']], [i], color=COLORS[name])
    axes[2].axvline(0., color='#777', linestyle='--', linewidth=1)
    axes[2].set(yticks=np.arange(4), yticklabels=[LABELS[n] for n in BRANCHES[1:]],
                title='Final held-out CE difference\nversus cross-entropy branch',
                xlabel='Nats; negative favors branch\nNominal paired whole-game 95% interval')
    axes[2].invert_yaxis(); axes[2].grid(axis='x', alpha=.2)
    for extension in ('png', 'svg'):
        figure.savefig(root / ('updates-and-guards.' + extension), dpi=150, bbox_inches='tight',
                       metadata={'Software': VERSION} if extension == 'png' else {'Date': None, 'Creator': VERSION})
    plt.close(figure)


def number(value):
    return '—' if value is None else f'{value:.6g}'


def markdown(result, comparisons, rl, hashes):
    lines = ['# Hartford learning-signal diagnostic', '',
        'This is a synthetic positive control for actor learning mechanics, using retained teacher-labeled '
        'states. It creates no new games and changes no production checkpoint. Five disposable branches '
        'restore the same original inherited-Adam checkpoint 10 (450K exposure), actor optimizer state and '
        'trainer RNG. The critic remains exact. Each branch receives the same 400 training games '
        '(136,725 choices), 400 whole-game holdouts (130,925 choices), two epochs and 512-choice minibatches.', '',
        'Guarded branches may backtrack and repeat rejected epoch attempts at a reduced learning rate. '
        'Those discarded attempts add computation; they are reported separately from accepted optimizer steps. '
        'Elapsed times describe diagnostic execution, not production throughput: native safety checks '
        'repeat gradient computation before applying an update.', '',
        'The teacher action is a fixed diagnostic target. The positive advantage is deliberately set to +1; '
        'its old log-probability is recomputed from the frozen initial actor. At that initial actor, ratio 1 '
        'makes the unclipped, entropy-free ratio-loss gradient equal to cross-entropy’s gradient. '
        'After parameters move, the objectives differ. The teacher did not sample actions from the actor, '
        'so this is **not an on-policy reinforcement-learning estimate**.', '',
        '## Fixed final states', '',
        '| Branch | Train CE | Held-out CE | Held-out accuracy | Teacher probability | Held-out mean/max KL | Ratio outside clipping band | Positive-advantage saturation | Accepted steps | Rejected attempts | Seconds |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in BRANCHES:
        b = result['branches'][name]; t, v = b['final']['training'], b['final']['validation']
        lines.append(f'| {LABELS[name]} | {t["cross_entropy"]:.6f} | {v["cross_entropy"]:.6f} | '
                     f'{100*v["accuracy"]:.2f}% | {v["teacher_probability"]:.6f} | '
                     f'{v["mean_kl"]:.6g} / {v["max_state_kl"]:.6g} | {100*v["clip_fraction"]:.2f}% | '
                     f'{100*v["positive_advantage_flat"]:.2f}% | '
                     f'{b["accepted_steps"]} | {b["rejected_epoch_attempts"]} | {b["elapsed_seconds"]:.1f} |')
    lines += ['', 'Initial measurements, full per-game denominators, deck/action-kind breakdowns, and every '
        'proposal remain in the source result. Final-state comparisons use the fixed terminal state; no '
        'checkpoint is selected for its held-out score. The outside-band fraction counts ratios below '
        'or above the clipping band; with advantage +1, only ratios above the upper edge flatten '
        'the clipped objective. The separate saturation column records that upper-edge fraction.', '',
        '![Learning versus policy displacement](learning-vs-kl.png)', '',
        'Open markers are tentative within-epoch states and may subsequently be rolled back. Filled markers '
        'are accepted states; crosses are restorations and stars are the final state. Lines show evaluation '
        'order, including reversals caused by rollback. The horizontal axis uses a symmetric-log scale '
        'with a linear region below KL 0.001. These are observed trajectories, not interpolated estimates '
        'of equivalent performance at an exactly matched KL.', '',
        '## Initial gradient and Adam-step parity', '',
        'The quantities below preserve the probe’s named comparisons, including unchanged-branch repeats '
        'used to characterize numerical variation. Gradient geometry is measured before Adam; parameter '
        'delta geometry measures the actual optimizer step. A large raw-gradient norm alone does not '
        'establish dominance of the Adam update.', '',
        '| Comparison | Norm A | Norm B | Difference norm | Relative difference | Maximum absolute difference | Cosine |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in geometries(result['parity']):
        lines.append('| ' + name.replace('parity/', '') + ' | ' + ' | '.join(number(row[k]) for k in
                     ('norm_a', 'norm_b', 'delta_norm', 'relative_delta', 'max_abs', 'cosine')) + ' |')
    flags = list(parity_flags(result['parity']))
    if flags:
        lines += ['', 'Recorded parity checks:'] + [f'- `{name}`: `{str(value).lower()}`' for name, value in flags]
    lines += ['', 'Recorded actual-step tolerances and raw/global-clipped gradient norms:',
              '```json', json.dumps({k: result['parity'][k] for k in
                ('tolerance', 'raw_gradient_norms', 'clipped_gradient_norms')}, indent=2, sort_keys=True), '```', '',
              'The probe accepts actual-step agreement only when both its recorded relative and absolute bounds pass; hard caps also apply. '
              'Adam geometry covers moment increments; iteration and learning-rate checks are separate.']
    lines += ['', '## Guard effects and paired held-out comparisons', '',
        'Each contrast is branch minus cross-entropy at the fixed final state. Negative CE differences '
        'favor the branch. Each contrast uses 4,000 bootstrap draws of paired whole-game blocks; each draw '
        'recomputes the choice-weighted ratio of total CE to total choices. Choices within a game are '
        'not treated as independent observations. Bounds are nominal and pointwise, conditional on this '
        'training set and these fitted models; they are not simultaneous or training-seed intervals.', '',
        '| Branch versus CE | Held-out CE difference | Nominal 95% interval |', '|---|---:|---:|']
    for name in BRANCHES[1:]:
        row = comparisons[name]
        lines.append(f'| {LABELS[name]} | {row["difference"]:+.6f} | [{row["ci95"][0]:+.6f}, {row["ci95"][1]:+.6f}] |')
    lines += ['', '![Accepted work and guard effects](updates-and-guards.png)', '',
        '| Branch | Epoch | Attempt | Accepted | Effective learning rate | Rejection reasons |',
        '|---|---:|---:|---|---:|---|']
    for name in BRANCHES:
        for proposal in result['branches'][name]['proposals']:
            lines.append(f'| {LABELS[name]} | {proposal["epoch"]} | {proposal["attempt"]} | '
                         f'{proposal["accepted"]} | {proposal["effective_learning_rate"]:.6g} | '
                         f'{json.dumps(proposal["reasons"], sort_keys=True)} |')
    if rl is not None:
        lines += ['', '## Separate analysis of retained real-RL updates', '',
            'This companion concerns original on-policy rollout records from different states and '
            'checkpoints. Its magnitudes are not directly comparable with the teacher positive control. '
            'The entropy-control replays did not reproduce the original committed production updates '
            'within the recorded tolerances. Training-set intervals describe these fixed fitted updates; '
            'they do not correct fitting bias.', '',
            '| Panel | Entropy coefficient | Metric | Training change | Held-out change | Held-out 95% interval |',
            '|---|---:|---|---:|---:|---:|']
        for panel, branches in rl.get('panels', {}).items():
            for coefficient, branch in branches.items():
                for metric, v in branch['holdout']['metrics'].items():
                    t = branch['training']['metrics'][metric]
                    ci = v['ci95']
                    lines.append(f'| {panel} | {coefficient} | {metric} | {number(t["change"])} | '
                                 f'{number(v["change"])} | [{number(ci[0])}, {number(ci[1])}] |')
        lines += ['', 'Companion warnings:', '```json', json.dumps(rl.get('warnings', []), indent=2), '```']
    lines += ['', '## Interpretation limits', '',
        '- This tests a known positive learning signal through different update rules; it does not test '
        'whether real terminal outcomes provide useful action credit.',
        '- Ratio clipping and KL guards deliberately restrict movement from one frozen initial policy. '
        'A smaller final imitation gain is an expected possible consequence, not evidence of a bug by itself.',
        '- The +1 advantage bypasses outcome estimation and advantage normalization. The synthetic action '
        'distribution is teacher-selected, not sampled on-policy.',
        '- The two-epoch inherited-Adam branches are not directly comparable to the previous five-epoch '
        'fresh-Adam imitation result or its 94% endpoint.',
        '- A matching initial gradient does not imply matching objectives or gradients after an update.',
        '- No playing-strength, teacher-quality, unseen-deck, or training-seed-generalization conclusion '
        'follows from this diagnostic.', '',
        'Input hashes:', '```json', json.dumps(hashes, indent=2, sort_keys=True), '```', '',
        '[Machine-readable report summary](report-summary.json) · [Learning figure SVG](learning-vs-kl.svg) '
        '· [Guard figure SVG](updates-and-guards.svg)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rl-input', type=Path)
    args = parser.parse_args()
    hashes = {'diagnostic': sha(args.input)}
    if args.rl_input:
        hashes['existing_rl_analysis'] = sha(args.rl_input)
    source_hash = sha(__file__)
    summary_path = args.output / 'report-summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        require(summary['input_sha256'] == hashes and summary['report_source_sha256'] == source_hash,
                'Existing report used different evidence or report source')
        for name, digest in summary['artifact_sha256'].items():
            require(sha(args.output / name) == digest, 'Existing report artifact changed: ' + name)
        print(json.dumps(dict(status='verified-existing', output=str(args.output))))
        return
    result = json.loads(args.input.read_text())
    validate(result)
    rl = json.loads(args.rl_input.read_text()) if args.rl_input else None
    if rl is not None:
        finite(rl)
    reference = result['branches']['ce']['final']['validation']
    comparisons = {}
    for index, name in enumerate(BRANCHES[1:], 1):
        seed = BOOTSTRAP_SEED + index
        draws = np.random.default_rng(seed).integers(0, 400, size=(BOOTSTRAP_RESAMPLES, 400))
        row = paired_ce(reference, result['branches'][name]['final']['validation'], draws, seed)
        original = result['comparisons'][name + '_vs_ce']
        require(original['seed'] == seed and original['resamples'] == BOOTSTRAP_RESAMPLES
                and original['games'] == 400 and original['mean'] == row['difference']
                and original['ci95'] == row['ci95'], 'Independent paired-bootstrap recomputation differs')
        comparisons[name] = row
    summary = dict(schema=1, version=VERSION, status='complete', new_games=0, production_updates=0,
        input_sha256=hashes, report_source_sha256=source_hash,
        scope='Synthetic known-signal update-mechanics diagnostic; no playing-strength evidence.',
        branches={name: {key: result['branches'][name][key] for key in
                  ('initial_proof', 'initial', 'final', 'accepted_steps', 'rejected_epoch_attempts',
                   'critic_exact', 'proposals', 'elapsed_seconds', 'final_artifacts')} for name in BRANCHES},
        parity=result['parity'], preparation=result['preparation'], final_holdout_ce_vs_ce=comparisons,
        existing_rl_analysis=rl)
    with tempfile.TemporaryDirectory(prefix='hartford-learning-signal-report-') as temporary:
        root = Path(temporary)
        plot(root, result, comparisons)
        artifacts = {name: (root / name).read_bytes() for name in
                     ('learning-vs-kl.png', 'learning-vs-kl.svg', 'updates-and-guards.png', 'updates-and-guards.svg')}
        artifacts['report.md'] = markdown(result, comparisons, rl, hashes).encode()
        for name, data in artifacts.items():
            path = args.output / name
            require(not path.exists() or path.read_bytes() == data, 'Existing report artifact differs: ' + name)
        for name, data in artifacts.items():
            retain(args.output / name, data)
        summary['artifact_sha256'] = {name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()}
        retain(summary_path, encoded(summary))
    print(json.dumps(dict(status='created', output=str(args.output), final_holdout_ce_vs_ce=comparisons), allow_nan=False))


if __name__ == '__main__':
    main()
