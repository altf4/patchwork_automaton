"""Reaudit the Adam experiment, retain outcomes, and report measured comparisons."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

from audit_training import read, sha, verify_files
from evaluate import COMPARISONS, protocol
from monitor import fetch, store


HERE = Path(__file__).resolve().parent


COLLECT = '''import json,sys
from contextlib import ExitStack
import fcntl
from pathlib import Path
launch=json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,str(Path(launch['project'])/'scripts/hartford-adam-ab'))
from audit_training import audit_arm,audit_schedules,read,static_files,verify_files
from evaluate import validate_guard
guard,resources=validate_guard(launch)
with ExitStack() as locks:
    paths=[Path(launch['output'])/'orchestrator.lock']
    paths.extend(Path(arm['output'])/'run.lock' for arm in launch['arms'].values())
    for path in paths:
        stream=locks.enter_context(path.open('r'))
        fcntl.flock(stream,fcntl.LOCK_SH|fcntl.LOCK_NB)
    files=static_files(launch)
    verify_files(files)
    training=read(launch['training_audit'])
    expected=dict(passed=True,games=100000,
        arms={name:audit_arm(launch,name) for name in ('inherited','fresh')},
        schedule_audit=audit_schedules(launch),preserved_files_checked=len(files))
    if training!=expected or training['schedule_audit']!=launch['schedule_audit']:
        raise ValueError('Fresh training audits differ from the pre-evaluation completion audits')
print(json.dumps(dict(launch=launch,guard=guard,resources=resources,training=training),allow_nan=False))
'''


def retain(path, value):
    """Keep original audit timestamps while rejecting changed downloaded evidence."""
    if path.exists():
        old = read(path)
        if ({key: item for key, item in old.items() if key != 'audited_at'}
                != {key: item for key, item in value.items() if key != 'audited_at'}):
            raise ValueError(f'Previously downloaded evidence changed: {path}')
    else:
        store(path, value)


def retain_bytes(path, value):
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f'Previously generated artifact changed: {path}')
    else:
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_bytes(value)
        temporary.replace(path)


def save_figure(figure, directory, stem):
    for extension in ('png', 'svg'):
        output = io.BytesIO()
        metadata = {'Date': None} if extension == 'svg' else {'Software': 'Hartford Adam experiment'}
        figure.savefig(output, format=extension, dpi=170, metadata=metadata)
        retain_bytes(directory / f'{stem}.{extension}', output.getvalue())


def plot(results, diagnostics, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    matplotlib.rcParams['svg.hashsalt'] = 'hartford-identity-adam-ab-v1'

    labels = ('Fresh vs inherited · 30,000 games', 'Inherited vs parent · 10,000 games', 'Fresh vs parent · 10,000 games')
    figure, axis = plt.subplots(figsize=(10.5, 4.7), facecolor='white')
    figure.subplots_adjust(left=.34, right=.94, top=.76, bottom=.26)
    figure.suptitle('Inherited versus fresh Adam state', x=.06, y=.95, ha='left', fontsize=21, fontweight='bold')
    figure.text(.06, .84, 'Same parent weights and RNG; ten 5,000-game updates per arm', fontsize=11, color='#52606d')
    bounds = []
    for i, name in enumerate(COMPARISONS):
        summary = results[name]['summary']
        score = summary['score']
        low, high = summary['score_ci95']
        bounds.extend([low, high])
        color = '#1768ac' if i == 0 else '#597080'
        axis.errorbar(score, i, xerr=[[score - low], [high - score]], fmt='o', color=color, capsize=5, markersize=8)
        axis.annotate(f'{score:.2%} ({low:.2%}–{high:.2%})', (score, i), xytext=(0, 13),
                      textcoords='offset points', ha='center', fontsize=10)
    axis.set_yticks(range(3), labels)
    axis.set_ylim(2.45, -.65)
    axis.set_xlim(max(0, min(.46, min(bounds) - .018)), min(1, max(.54, max(bounds) + .018)))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.axvline(.5, ls='--', color='#7b8794', lw=1)
    axis.set_xlabel('First agent’s score (wins + half draws)')
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.tick_params(axis='y', length=0)
    figure.text(.06, .12, '100 balanced ordered Hartford matchups. Error bars: pointwise 95% Hoeffding intervals.',
                fontsize=9, color='#52606d')
    figure.text(.06, .07, 'One training run per Adam state. Intervals describe game sampling for these checkpoints.',
                fontsize=9, color='#52606d')
    save_figure(figure, directory, 'comparisons')
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.4), facecolor='white', constrained_layout=True)
    figure.suptitle('Measured training costs and whole-game holdout diagnostics', fontsize=15)
    colors = {'inherited': '#1768ac', 'fresh': '#cb6b28'}
    for name, info in diagnostics.items():
        curve = info['curve']
        games = [row['collection_games'] / 1000 for row in curve]
        for metric, axis, title in (
                ('holdout_mse_after', axes[0, 0], 'Holdout critic MSE after update'),
                ('holdout_policy_gain', axes[0, 1], 'Holdout policy surrogate gain'),
                ('rejected_epochs', axes[1, 0], 'Rejected actor epoch attempts')):
            axis.plot(games, [row[metric] for row in curve], marker='o', ms=3, label=name.title(), color=colors[name])
            axis.set_title(title, fontsize=11)
            axis.set_xlabel('New collection games (thousands)')
            axis.spines[['top', 'right']].set_visible(False)
            axis.grid(alpha=.15)
    axes[0, 0].legend(frameon=False)
    axes[0, 1].axhline(0, color='#7b8794', ls='--', lw=1)
    cost_axis = axes[1, 1]
    bottom = [0., 0.]
    for field, label, color in (('collection_seconds', 'Collection', '#1768ac'),
                               ('update_seconds', 'Update', '#cb6b28'),
                               ('validation_seconds', 'Holdout', '#7c8c72')):
        values = [diagnostics[name]['phases'][field] / 3600 for name in ('inherited', 'fresh')]
        cost_axis.bar(['Inherited', 'Fresh'], values, bottom=bottom, label=label, color=color)
        bottom = [a + b for a, b in zip(bottom, values)]
    cost_axis.set_title('Measured phase time', fontsize=11)
    cost_axis.set_ylabel('Hours')
    cost_axis.spines[['top', 'right']].set_visible(False)
    cost_axis.legend(frameon=False, fontsize=8)
    save_figure(figure, directory, 'training-diagnostics')
    plt.close(figure)


def build_report(launch, training, results, audits, resources):
    rows = ['# Inherited versus fresh Adam state', '',
            'Both arms start from the same compact control policy, lineage checkpoint 200 at 400,000 exposure games. '
            'The fresh arm resets both Adam moment sets and iteration counters only at local checkpoint zero; '
            'the inherited arm retains them. Policy weights, saved trainer RNG, opponent bank, collection schedule '
            'and all training settings are matched. Both finish at local checkpoint 10, lineage 210 and 450,000 exposure games.', '',
            f"Parent policy SHA256: `{launch['parent_policy_sha256']}`.", '',
            '| Comparison | Games | Wins | Draws | Losses | Score | Pointwise 95% interval |',
            '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name, result in results.items():
        s = result['summary']
        rows.append(f"| {name} | {s['games']:,} | {s['wins']:,} | {s['draws']:,} | {s['losses']:,} | "
                    f"{s['score']:.2%} | {s['score_ci95'][0]:.2%}–{s['score_ci95'][1]:.2%} |")
    rows += ['', '![Endpoint comparisons](comparisons.png)', '',
             'Each panel balances all 100 ordered Hartford deck matchups, seats and starting players. '
             'Score is wins plus half draws. These are pointwise Hoeffding intervals for the fixed checkpoints; '
             'one run per arm does not measure training-seed variability or unseen-opponent generalization.', '',
             '| Measured training quantity | Inherited | Fresh |', '| --- | ---: | ---: |']
    for field, label, fmt in (
            ('wall_seconds', 'Recorded run elapsed time (hours)', lambda n: f'{n / 3600:.3f}'),
            ('measured_phase_seconds', 'Collection + update + holdout (hours)', lambda n: f'{n / 3600:.3f}'),
            ('mean_round_holdout_mse_before', 'Mean round holdout MSE before update', lambda n: f'{n:.6f}'),
            ('mean_round_holdout_mse_after', 'Mean round holdout MSE after update', lambda n: f'{n:.6f}'),
            ('mean_round_holdout_policy_gain', 'Mean round holdout policy surrogate gain', lambda n: f'{n:.6f}'),
            ('rejected_epochs', 'Rejected actor epoch attempts', str),
            ('updates_with_rejections', 'Updates with any rejected actor epoch', str),
            ('accepted_actor_steps', 'Accepted actor optimizer steps', str),
            ('critic_steps', 'Critic optimizer steps', str)):
        values = [fmt(training['arms'][name]['diagnostics'][field]) for name in ('inherited', 'fresh')]
        rows.append(f'| {label} | {values[0]} | {values[1]} |')
    rows += ['', '![Training diagnostics](training-diagnostics.png)', '',
             'Holdout summaries average the ten round-level metrics; the evolving policies can encounter different '
             'states despite matched whole-game seeds. Recorded run elapsed time includes preparation-to-training '
             'waiting and interruptions; measured phase time covers the recorded committed rounds. Rejected actor '
             'epoch attempts are rolled back and may be retried; they are not counts of wholly rejected PPO updates.', '',
             f"The guarded suite ran for {resources['elapsed_seconds'] / 3600:.3f} hours. "
             f"Minimum sampled available RAM was {resources['minimum_available_gib']:.3f} GiB; "
             f"peak process-group RSS was {resources['peak_process_group_rss_bytes'] / 1024 ** 3:.3f} GiB.", '',
             '| Endpoint | Recorded attempt hours | Attempts missing final timing | Adjudicated games | Reasons |',
             '| --- | ---: | ---: | ---: | --- |']
    for name, evidence in audits.items():
        summary = results[name]['summary']
        rows.append(f"| {name} | {evidence['evaluation_recorded_attempt_seconds'] / 3600:.3f} | "
                    f"{evidence['attempts_without_finished_timing']} | {summary['adjudicated_games']} | "
                    f"{json.dumps(summary['adjudication_reasons'], sort_keys=True)} |")
    rows += ['', 'Both training histories were independently reaudited at finalization. Every saved model and both '
             'optimizers are finite; Adam counters match accepted optimizer work without a later reset. '
             'Checkpoint-zero transfer proofs verify identical policy bytes and RNG and the intended optimizer state. '
             'The previous experiment, parent, frozen opponents, engine and source hashes remain preserved. '
             'All 50,000 evaluation identities are disjoint, all outcomes match their original durable handoffs, '
             'and adjudication diagnostics are hashed. Summaries are recomputed from the retained outcomes. '
             'The guard exited successfully, its canonical argv digest and formatted command file were separately '
             'verified, its process group is absent, and the Windows awake helper released cleanly.', '',
             'Artifacts: [completion audit](endpoint-completion-audit.json), [training audit](training-audit.json), '
             '[training diagnostics](training-diagnostics.json), [endpoint results](endpoint-results.json).', '']
    return '\n'.join(rows)


def finish():
    launch_path = HERE / 'launch.json'
    launch = read(launch_path)
    completion = HERE / 'completion.json'
    if completion.exists():
        result = read(completion)
        if result['status'] != 'complete' or result['launch_sha256'] != sha(launch_path):
            raise ValueError('Completion record differs from this launch')
        verify_files({str(HERE / name): digest for name, digest in result['artifact_sha256'].items()})
        return result

    python = launch['remote']['venv_python']
    state = fetch(launch, [python, '-c', COLLECT, launch['remote_launch']], timeout=1200)
    if state['launch'] != launch:
        raise ValueError('Local and remote launch records differ')
    training = state['training']
    if (training['passed'] is not True or training['games'] != 100000
            or set(training['arms']) != {'inherited', 'fresh'}
            or not all(arm['passed'] and arm['games'] == 50000 for arm in training['arms'].values())):
        raise ValueError('Both training completion audits are required')
    retain(HERE / 'training-audit.json', training)
    retain(HERE / 'guard-audit.json', state['resources'])
    seen_ids, seen_seeds = set(), set()
    results, audits = {}, {}
    artifacts = [HERE / 'training-audit.json', HERE / 'guard-audit.json']
    for name in COMPARISONS:
        expected = protocol(launch, name)
        value = fetch(launch, [python, launch['evaluations'][name]['script'], '--launch',
                              launch['remote_launch'], '--comparison', name, '--audit-only'], timeout=1200)
        payload = base64.b64decode(value.pop('games_gzip_b64'), validate=True)
        evidence, result, manifest = value['audit'], value['result'], value['manifest']
        if (evidence['passed'] is not True or evidence['games'] != expected['games']
                or hashlib.sha256(payload).hexdigest() != evidence['games_gzip_sha256']
                or manifest['config'] != expected or manifest['engine'] != launch['engine']
                or evidence['resources'] != state['resources']):
            raise ValueError(f'Downloaded endpoint failed verification: {name}')
        rows = json.loads(gzip.decompress(payload))
        ids, seeds = {row['index'] for row in rows}, {row['seed'] for row in rows}
        if (len(rows) != expected['games'] or seen_ids & ids or seen_seeds & seeds
                or ids != set(range(expected['game_index_base'], expected['game_index_base'] + expected['games']))
                or seeds != set(range(expected['seed'], expected['seed'] + expected['games']))):
            raise ValueError(f'Wrong or overlapping endpoint identities: {name}')
        seen_ids.update(ids)
        seen_seeds.update(seeds)
        directory = HERE / name
        directory.mkdir(exist_ok=True)
        for key, item in value.items():
            path = directory / (key + '.json')
            retain(path, item)
            artifacts.append(path)
        path = directory / 'games.json.gz'
        retain_bytes(path, payload)
        artifacts.append(path)
        results[name], audits[name] = result, read(directory / 'audit.json')
    if seen_ids != set(range(50000)) or len(seen_seeds) != 50000:
        raise ValueError('Incomplete final evaluation')
    diagnostics = {name: evidence['diagnostics'] for name, evidence in training['arms'].items()}
    retain(HERE / 'training-diagnostics.json', diagnostics)
    retain(HERE / 'endpoint-results.json', results)
    retain(HERE / 'endpoint-completion-audit.json', dict(passed=True, games=50000, panels=audits,
           both_training_audits_passed=True, training_reaudited_after_guard_exit=True,
           all_ids_and_seeds_disjoint=True, guard_exit_code=0, resources=state['resources']))
    plot(results, diagnostics, HERE)
    retain_bytes(HERE / 'report.md', build_report(launch, training, results, audits, state['resources']).encode())
    artifacts += [HERE / name for name in ('training-diagnostics.json', 'endpoint-results.json',
                  'endpoint-completion-audit.json', 'comparisons.png', 'comparisons.svg',
                  'training-diagnostics.png', 'training-diagnostics.svg', 'report.md')]
    comparisons = {}
    for name, result in results.items():
        summary = result['summary']
        comparisons[name] = {key: summary[key] for key in ('games', 'wins', 'losses', 'draws', 'score', 'score_ci95',
                                                          'adjudicated_games', 'adjudication_reasons')}
    completed = dict(status='complete', finished_at=state['guard']['finished_at'], collection_games=100000,
                     evaluation_games=50000, launch_sha256=sha(launch_path), training=training['arms'],
                     training_diagnostics=diagnostics, comparisons=comparisons, resources=state['resources'],
                     artifact_sha256={str(path.relative_to(HERE)): sha(path) for path in artifacts})
    store(completion, completed)
    return completed


if __name__ == '__main__':
    print(json.dumps(finish(), indent=2, allow_nan=False))
