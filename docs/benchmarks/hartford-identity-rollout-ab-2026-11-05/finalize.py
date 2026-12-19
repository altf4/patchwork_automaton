"""Audit and download the fixed 50K endpoint, then plot the three comparisons."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

from audit_training import read, sha, verify_files
from evaluate import COMPARISONS, protocol
from monitor import fetch, store


HERE = Path(__file__).resolve().parent
GUARD_AUDIT = HERE / 'final-audit-command-recovery-v1'


def retain(path, value):
    """Retain original audit timestamps on an interrupted finalizer retry."""
    if path.exists():
        old = read(path)
        if ({key: item for key, item in old.items() if key != 'audited_at'}
                != {key: item for key, item in value.items() if key != 'audited_at'}):
            raise ValueError(f'Previously downloaded evidence changed: {path}')
    else:
        store(path, value)


def plot(results, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = ('5K vs 1K · 30,000 games', '1K vs starting agent · 10,000 games', '5K vs starting agent · 10,000 games')
    figure, axis = plt.subplots(figsize=(10.5, 4.7), facecolor='white')
    figure.subplots_adjust(left=.34, right=.94, top=.76, bottom=.26)
    figure.suptitle('Games per PPO update', x=.06, y=.95, ha='left', fontsize=21, fontweight='bold')
    figure.text(.06, .84, 'Both agents received 50,000 collection games from the same checkpoint', fontsize=11, color='#52606d')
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
    figure.text(.06, .12, 'Balanced across 100 ordered Hartford matchups. Error bars show pointwise 95% Hoeffding intervals.',
                fontsize=9, color='#52606d')
    figure.text(.06, .07, 'One training run per batch size. Intervals describe game sampling for these checkpoints.',
                fontsize=9, color='#52606d')
    for extension in ('png', 'svg'):
        path = directory / f'comparisons.{extension}'
        if not path.exists():
            temporary = path.with_name(path.stem + '.tmp.' + extension)
            figure.savefig(temporary, dpi=170)
            temporary.replace(path)
    plt.close(figure)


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
    collect = '''import hashlib,json,statistics,sys
from pathlib import Path
launch=json.loads(Path(sys.argv[1]).read_text())
guard=json.loads((Path(launch['guard'])/'guard-status.json').read_text())
audit=json.loads(Path(launch['training_audit']).read_text())
recovery = launch.get('audit_recovery')
if recovery:
    def sha(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    if sha(recovery['record']) != recovery['sha256']:
        raise ValueError('Audit recovery record changed')
    files = json.loads(Path(recovery['control_preservation']).read_text())
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f'Original control artifact changed: {path}')
    recovery = dict(recovery, control_files_verified=len(files))
diagnostics = {}
for name, arm in launch['arms'].items():
    rows = json.loads((Path(arm['output'])/'report.json').read_text())['rounds']
    diagnostics[name] = dict(
        mean_round_holdout_mse_before=statistics.fmean(r['validation']['value_before']['mse'] for r in rows),
        mean_round_holdout_mse_after=statistics.fmean(r['validation']['value_after']['mse'] for r in rows),
        mean_round_holdout_policy_gain=statistics.fmean(r['validation']['policy_surrogate_gain']['mean'] for r in rows),
        rejected_epochs=sum(r['update']['rejected_epochs'] for r in rows),
        accepted_actor_steps=sum(r['update']['accepted_steps'] for r in rows),
        critic_steps=sum(r['update']['critic_steps'] for r in rows))
print(json.dumps(dict(launch=launch, guard=guard, training=audit, diagnostics=diagnostics, audit_recovery=recovery)))
'''
    state = fetch(launch, [python, '-c', collect, launch['remote_launch']])
    if state['launch'] != launch:
        raise ValueError('Local and remote launch records differ')
    guard = state['guard']
    if guard['status'] != 'exited' or guard['guard_exit_code'] != 0 or guard['child_exit_code'] != 0:
        raise ValueError('Final guard exit is not healthy')
    training = state['training']
    if (training['passed'] is not True or training['games'] != 100000
            or set(training['arms']) != {'control', 'large'}
            or not all(arm['passed'] and arm['games'] == 50000 for arm in training['arms'].values())):
        raise ValueError('Both training completion audits are required')
    retain(HERE / 'training-audit.json', training)
    seen_ids, seen_seeds = set(), set()
    results, audits = {}, {}
    audit_source = GUARD_AUDIT / 'audit_only.py'
    failure_record = GUARD_AUDIT / 'original-failure.json'
    artifacts = [HERE / 'training-audit.json', audit_source, failure_record]
    for name in COMPARISONS:
        expected = protocol(launch, name)
        value = fetch(launch, [python, '-c', audit_source.read_text(), launch['remote_launch'], name], timeout=600)
        payload = base64.b64decode(value.pop('games_gzip_b64'), validate=True)
        evidence, result, manifest = value['audit'], value['result'], value['manifest']
        if (evidence['passed'] is not True or evidence['games'] != expected['games']
                or hashlib.sha256(payload).hexdigest() != evidence['games_gzip_sha256']
                or manifest['config'] != expected or manifest['engine'] != launch['engine']
                or evidence['guard_command_verification']['command_sha256'] != guard['command_sha256']):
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
        if path.exists() and sha(path) != evidence['games_gzip_sha256']:
            raise ValueError('Previously downloaded outcome archive changed')
        if not path.exists():
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(payload)
            temporary.replace(path)
        artifacts.append(path)
        results[name], audits[name] = result, read(directory / 'audit.json')
    if seen_ids != set(range(50000)) or len(seen_seeds) != 50000:
        raise ValueError('Incomplete final evaluation')
    retain(HERE / 'endpoint-results.json', results)
    retain(HERE / 'endpoint-completion-audit.json', dict(passed=True, games=50000, panels=audits,
           both_training_audits_passed=True, all_ids_and_seeds_disjoint=True, guard_exit_code=0,
           audit_recovery=state['audit_recovery'], final_guard_audit_recovery=dict(
               failure=read(failure_record), audit_only_sha256=sha(audit_source))))
    plot(results, HERE)
    artifacts += [HERE / name for name in ('endpoint-results.json', 'endpoint-completion-audit.json',
                                           'comparisons.png', 'comparisons.svg')]
    comparisons = {}
    for name, result in results.items():
        summary = result['summary']
        comparisons[name] = {key: summary[key] for key in ('games', 'wins', 'losses', 'draws', 'score', 'score_ci95',
                                                          'adjudicated_games', 'adjudication_reasons')}
    completed = dict(status='complete', finished_at=guard['finished_at'], collection_games=100000,
                     evaluation_games=50000, launch_sha256=sha(launch_path), training=training['arms'],
                     training_diagnostics=state['diagnostics'],
                     comparisons=comparisons, artifact_sha256={str(path.relative_to(HERE)): sha(path) for path in artifacts})
    store(completion, completed)
    return completed


if __name__ == '__main__':
    print(json.dumps(finish(), indent=2, allow_nan=False))
