"""Render retained-game entropy diagnostics without new games or model updates."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
PANELS = {'round-0009': (9, 8), 'round-0010': (10, 9)}
BRANCHES = {'entropy-0.01': .01, 'entropy-0': 0.}
COLORS = {'entropy-0.01': '#1768ac', 'entropy-0': '#c86828'}
PAIRED_PLOTS = (
    ('clipped_advantage_gain', 'Clipped surrogate gain'),
    ('unclipped_advantage_gain', 'Unclipped surrogate gain'),
    ('entropy', 'Entropy (nats per choice)'),
    ('clipping_penalty', 'Clipping penalty'),
)
SUMMARY_METRICS = ('choices', 'value_samples', 'entropy', 'normalized_entropy', 'top_probability',
                   'effective_actions', 'unclipped_advantage_gain', 'clipped_advantage_gain',
                   'clipping_penalty', 'kl', 'value_mse')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n'


def retain(path, data):
    """Publishing or retrying never replaces a different existing artifact."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing report artifact differs; choose a new output directory: {path}')
        return
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def finite(value):
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite diagnostic result')


def metrics(value):
    """Accept direct summaries or explicit summary/game-row containers."""
    return value.get('summary', value)


def validate_result(result):
    finite(result)
    if (result.get('schema') != 1 or result.get('status') not in ('passed', 'complete')
            or result.get('passed', True) is not True or result.get('new_games') != 0
            or result.get('production_updates') != 0 or result.get('frozen_rollouts') is not True
            or result.get('preservation', {}).get('unchanged') is not True
            or set(result['panels']) != set(PANELS)):
        raise ValueError('The two completed, preserved, retained-game panels are required')
    for name, (round_id, checkpoint_round) in PANELS.items():
        panel = result['panels'][name]
        dataset = panel['dataset']
        if (panel['round'] != round_id or panel['checkpoint_round'] != checkpoint_round
                or dataset['training_games'] != 4000 or dataset['holdout_games'] != 1000
                or set(panel['branches']) != set(BRANCHES)
                or panel['gradient_decomposition']['entropy_weight'] != .01):
            raise ValueError('Diagnostic panel changed its checkpoint, split or entropy arms: ' + name)
        proofs = []
        for branch, coefficient in BRANCHES.items():
            value = panel['branches'][branch]
            proof = value['initial_state_proof']
            if (value['entropy_weight'] != coefficient or proof['all_original_arrays_exact'] is not True
                    or proof['original_model_manifest_exact'] is not True or value['update_seconds'] < 0):
                raise ValueError('Branch is not an exact full-state restore: ' + branch)
            proofs.append({key: proof[key] for key in ('original_checkpoint_hashes', 'model_sha256',
                'actor_adam_sha256', 'critic_adam_sha256', 'rng_state', 'optimizer_steps', 'critic_optimizer_steps')})
            for partition in ('training', 'holdout'):
                for moment in ('before', 'after'):
                    summary = metrics(value[partition][moment])
                    if (summary['choices'] <= 0 or summary['value_samples'] <= 0
                            or any(key not in summary for key in SUMMARY_METRICS)):
                        raise ValueError('Missing diagnostic metric or empty usable samples')
        if proofs[0] != proofs[1]:
            raise ValueError('Branches do not start with identical weights, both Adam states and RNG')
        for metric, value in panel['paired_holdout'].items():
            if (value['direction'] != 'zero_minus_0.01' or not 0 < value['games'] <= 1000
                    or len(value['ci95']) != 2 or value['ci95'][0] > value['ci95'][1]
                    or value['se'] < 0):
                raise ValueError('Invalid paired whole-game interval: ' + metric)
        for metric, _ in PAIRED_PLOTS:
            if metric not in panel['paired_holdout']:
                raise ValueError('Missing paired holdout metric: ' + metric)
    return result


def panel_label(name):
    round_id, checkpoint_round = PANELS[name]
    return f'Round {round_id} · CP {checkpoint_round}'


def number(value, digits=6):
    if value is None:
        return 'undefined (zero norm)'
    return f'{value:.{digits}g}'


def reproduction_status(value):
    if not value or value.get('applicable') is not True:
        return 'Not applicable', []
    failures = []
    checked = 0
    for group in ('weights', 'update_metrics', 'validator_metrics'):
        for name, evidence in value.get(group, {}).items():
            checked += 1
            if evidence.get('within_tolerance') is not True:
                failures.append(group + '.' + name)
    for name in ('optimizer_steps_equal', 'critic_optimizer_steps_equal', 'rng_state_equal'):
        checked += 1
        if value.get(name) is not True:
            failures.append(name)
    if checked == 3:
        failures.append('missing numerical comparisons')
    return ('Within recorded tolerances' if not failures else 'Mismatch'), failures


def compact_summary(result, input_sha256):
    panels = {}
    for name, panel in result['panels'].items():
        branches = {}
        for branch, value in panel['branches'].items():
            branches[branch] = dict(entropy_weight=value['entropy_weight'], update_seconds=value['update_seconds'],
                update={key: value['update'].get(key) for key in ('accepted_steps', 'rejected_epochs', 'early_stop',
                    'critic_steps', 'optimizer_steps', 'critic_optimizer_steps', 'exact_kl', 'max_state_kl')},
                control_reproduction=value.get('control_reproduction'),
                **{partition: {moment: {key: metrics(value[partition][moment])[key] for key in SUMMARY_METRICS}
                               for moment in ('before', 'after')} for partition in ('training', 'holdout')})
        panels[name] = dict(round=panel['round'], checkpoint_round=panel['checkpoint_round'],
                            dataset=panel['dataset'], normalization=panel['normalization'],
                            gradient_decomposition=panel['gradient_decomposition'], branches=branches,
                            paired_holdout=panel['paired_holdout'])
    return dict(schema=1, status='complete', input_sha256=input_sha256, new_games=0, production_updates=0,
                scope='Mechanism diagnostic on retained observations; no new playing-strength evidence.',
                direction='All paired differences are entropy 0 minus entropy 0.01.',
                panels=panels, preservation=result['preservation'], limitations=result.get('limitations', []))


def build_markdown(result, input_sha256):
    lines = ['# Entropy coefficient on retained Hartford games', '',
        'This diagnostic replays one complete PPO update at entropy coefficients 0.01 and 0 for each of two '
        'inherited checkpoints: CP 8 with round 9 games, and CP 9 with round 10 games. Each panel reuses its '
        'original 4,000 training and 1,000 whole-game holdout attempts. Branches start from identical model '
        'weights, actor Adam state, critic Adam state and saved trainer RNG. All updates are disposable; '
        '**no new games or production updates were run.**', '',
        'The comparisons measure the effect of removing the entropy term on these retained observations. '
        'A surrogate gain is not a win rate. These two selected checkpoints do not establish a playing-strength '
        'benefit or between-run reliability.', '',
        '## Gradient mechanism', '',
        'The reward gradient is the gradient of the negative clipped PPO surrogate. The entropy gradient '
        'includes its loss sign and coefficient: ∇(−0.01 × entropy). A negative cosine means the two loss '
        'gradients oppose each other. Norm ratios describe raw gradients before global norm clipping and '
        'Adam preconditioning; they are not ratios of actual parameter updates.', '',
        '| Panel | Reward gradient norm | Weighted entropy gradient norm | Norm ratio | Cosine | Opposing projection ratio |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in PANELS:
        geometry = result['panels'][name]['gradient_decomposition']['aggregate']
        values = [number(geometry[key]) for key in ('reward_norm', 'entropy_norm', 'entropy_to_reward_norm_ratio',
                                                   'cosine', 'opposing_projection_ratio')]
        lines.append('| ' + panel_label(name) + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '![Gradient norms and alignment](gradient-decomposition.png)', '',
              'Diamonds show the aggregate geometry; faint points show individual measured minibatches. '
              'An aggregate norm ratio can differ from minibatch ratios because gradients cancel when averaged.']
    for name in PANELS:
        lines += ['', f"{panel_label(name)} reduction: {result['panels'][name]['gradient_decomposition']['reduction']}"]
    lines += ['', '## Paired holdout differences', '',
        'Every difference below is **entropy 0 minus entropy 0.01**, using the same held-out game blocks. '
        'Positive surrogate differences favor coefficient 0 on this local proxy. Positive entropy differences '
        'mean coefficient 0 remained more stochastic; lower KL and MSE are reported descriptively. '
        'The 95% intervals are pointwise paired whole-game intervals, conditional on the retained data and '
        'these starting checkpoints. They do not cover training-run variability or new game outcomes.', '',
        '| Panel | Metric | Difference | 95% interval | Game blocks |', '| --- | --- | ---: | --- | ---: |']
    for name in PANELS:
        for metric, value in result['panels'][name]['paired_holdout'].items():
            lines.append(f"| {panel_label(name)} | {metric.replace('_', ' ')} | {number(value['mean'])} | "
                         f"{number(value['ci95'][0])} to {number(value['ci95'][1])} | {value['games']} |")
    lines += ['', '![Paired holdout differences](paired-holdout.png)', '',
        '## Entropy and complete-update behavior', '',
        '| Panel | Coefficient | Training entropy before → after | Holdout entropy before → after | '
        'Accepted actor steps | Rejected epoch attempts | Critic steps | Update seconds |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |']
    for name in PANELS:
        for branch, coefficient in BRANCHES.items():
            value = result['panels'][name]['branches'][branch]
            entropy = [f"{number(metrics(value[partition]['before'])['entropy'])} → "
                       f"{number(metrics(value[partition]['after'])['entropy'])}" for partition in ('training', 'holdout')]
            update = value['update']
            lines.append(f"| {panel_label(name)} | {coefficient:g} | {' | '.join(entropy)} | "
                         f"{update['accepted_steps']} | {update['rejected_epochs']} | {update['critic_steps']} | "
                         f"{value['update_seconds']:.2f} |")
    lines += ['', '![Entropy changes on retained observations](entropy-changes.png)', '',
        'Entropy is averaged over genuine choice states and expressed in nats. Single-action states do not '
        'contribute to the actor objective. Attempted game counts include any original adjudications; usable '
        'trajectory and choice counts are retained in the result. The full update keeps the production Adam, '
        'clipping, critic and trust-guard logic. Different guard rejections or accepted steps are part of the '
        'observed branch effect, so final-model differences need not equal the initial raw-gradient difference.', '',
        '## Production control reproduction', '',
        'Coefficient 0.01 is compared with the original committed update. This check is distinct from '
        'the exact starting-state proof and the coefficient 0 versus 0.01 comparison. Numerical tolerances '
        'are diagnostic; a completed probe alone does not mean this control reproduced the production result.', '',
        '| Panel | Coefficient 0.01 replay | Checks outside tolerance or unequal |',
        '| --- | --- | --- |']
    for name in PANELS:
        status, failures = reproduction_status(result['panels'][name]['branches']['entropy-0.01'].get('control_reproduction'))
        lines.append(f"| {panel_label(name)} | {status} | {', '.join(failures) if failures else '—'} |")
    if any(reproduction_status(result['panels'][name]['branches']['entropy-0.01'].get('control_reproduction'))[0]
           != 'Within recorded tolerances' for name in PANELS):
        lines += ['', '**Interpretation limit:** at least one coefficient 0.01 replay did not establish '
                  'reproduction of the original committed update within the recorded tolerances. '
                  'The disposable branch comparison alone cannot explain the production result.']
    lines += ['',
        '## Provenance and limits', '',
        f"Input result SHA256: `{input_sha256}`. All {result['preservation']['files']:,} pinned input files "
        'were reported unchanged. Full checkpoint proofs, normalization, usable sample counts, update metrics '
        'and control-reproduction details remain in the input result and [report summary](report-summary.json).']
    for limitation in result.get('limitations', []):
        lines += ['', str(limitation)]
    lines.append('')
    return '\n'.join(lines)


def plotting():
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'hartford-entropy-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt'] = 'hartford-entropy-diagnostic-v1'
    return plt


def save_figure(figure, output, stem):
    paths = []
    for suffix in ('png', 'svg'):
        buffer = io.BytesIO()
        metadata = {'Date': None} if suffix == 'svg' else {'Software': 'Hartford entropy diagnostic'}
        figure.savefig(buffer, format=suffix, dpi=170, metadata=metadata)
        path = output / f'{stem}.{suffix}'
        retain(path, buffer.getvalue())
        paths.append(path)
    return paths


def style(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis='y', alpha=.15)


def plot_gradients(result, output):
    plt = plotting()
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    figure.suptitle('Entropy gradient size and alignment before the PPO update', fontsize=14)
    for axis, metric, label in ((axes[0], 'entropy_to_reward_norm_ratio', 'Weighted entropy norm / reward norm'),
                                (axes[1], 'cosine', 'Cosine of signed loss gradients')):
        for index, name in enumerate(PANELS):
            decomposition = result['panels'][name]['gradient_decomposition']
            values = [row[metric] for row in decomposition['minibatches'] if row[metric] is not None]
            x = [index + .22 * ((i % 31) / 30 - .5) for i in range(len(values))]
            axis.scatter(x, values, s=10, color='#597080', alpha=.18, linewidths=0)
            aggregate = decomposition['aggregate'][metric]
            if aggregate is not None:
                axis.scatter([index], [aggregate], marker='D', color='#1768ac', s=60, zorder=4)
                axis.annotate(number(aggregate, 4), (index, aggregate), xytext=(10, 5),
                              textcoords='offset points', fontsize=10)
        axis.set_xticks(range(len(PANELS)), [panel_label(name) for name in PANELS])
        axis.set_xlim(-.5, 1.6)
        axis.set_ylabel(label)
        style(axis)
    axes[0].axhline(1., color='#7b8794', ls='--', lw=1)
    axes[0].set_ylim(bottom=0)
    axes[1].axhline(0., color='#7b8794', ls='--', lw=1)
    axes[1].set_ylim(-1.08, 1.08)
    paths = save_figure(figure, output, 'gradient-decomposition')
    plt.close(figure)
    return paths


def plot_paired(result, output):
    plt = plotting()
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    figure.subplots_adjust(left=.13, right=.98, bottom=.11, top=.86, wspace=.52, hspace=.67)
    figure.suptitle('Paired holdout differences: entropy 0 minus entropy 0.01', fontsize=14, y=.97)
    for axis, (metric, label) in zip(axes.flat, PAIRED_PLOTS):
        for index, name in enumerate(PANELS):
            value = result['panels'][name]['paired_holdout'][metric]
            mean, (low, high) = value['mean'], value['ci95']
            # Bootstrap percentile bounds need not enclose the point estimate.
            axis.hlines(index, low, high, color='#1768ac', linewidth=2)
            axis.plot([low, high], [index, index], '|', color='#1768ac', ms=10)
            axis.scatter([mean], [index], color='#1768ac', s=38, zorder=4)
        axis.axvline(0., color='#7b8794', ls='--', lw=1)
        axis.set_yticks(range(len(PANELS)), [panel_label(name) for name in PANELS])
        axis.set_ylim(len(PANELS) - .4, -.6)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        formatter = ScalarFormatter(useMathText=True, useOffset=False)
        formatter.set_powerlimits((-3, 3))
        axis.xaxis.set_major_formatter(formatter)
        axis.set_xlabel('Difference with pointwise 95% interval')
        axis.set_title(label, fontsize=11)
        style(axis)
    paths = save_figure(figure, output, 'paired-holdout')
    plt.close(figure)
    return paths


def plot_entropy_changes(result, output):
    plt = plotting()
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    figure.suptitle('Entropy change after one complete update on the retained observations', fontsize=13)
    for axis, partition in zip(axes, ('training', 'holdout')):
        for branch_index, (branch, coefficient) in enumerate(BRANCHES.items()):
            x, changes = [], []
            for panel_index, name in enumerate(PANELS):
                value = result['panels'][name]['branches'][branch][partition]
                x.append(panel_index + (branch_index - .5) * .32)
                changes.append(metrics(value['after'])['entropy'] - metrics(value['before'])['entropy'])
            axis.bar(x, changes, width=.3, color=COLORS[branch], label=f'Entropy coefficient {coefficient:g}')
        axis.axhline(0., color='#7b8794', lw=1)
        axis.set_xticks(range(len(PANELS)), [panel_label(name) for name in PANELS])
        axis.set_ylabel('After − before entropy (nats per choice)')
        axis.set_title('Training partition' if partition == 'training' else 'Whole-game holdout')
        style(axis)
    figure.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False, fontsize=9)
    paths = save_figure(figure, output, 'entropy-changes')
    plt.close(figure)
    return paths


def render(input_path, output):
    input_path, output = Path(input_path).resolve(), Path(output).resolve()
    result = validate_result(json.loads(input_path.read_text()))
    input_sha256 = sha(input_path)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for plot in (plot_gradients, plot_paired, plot_entropy_changes):
        artifacts.extend(plot(result, output))
    path = output / 'report.md'
    retain(path, build_markdown(result, input_sha256).encode())
    artifacts.append(path)
    summary = compact_summary(result, input_sha256)
    summary.update(report_source_sha256=sha(__file__),
                   artifact_sha256={path.name: sha(path) for path in artifacts})
    retain(output / 'report-summary.json', canonical(summary))
    return dict(status='complete', input_sha256=input_sha256, new_games=0, production_updates=0,
                output=str(output), artifacts=[path.name for path in artifacts] + ['report-summary.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'result.json')
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(render(args.input, args.output), indent=2))


if __name__ == '__main__':
    main()
