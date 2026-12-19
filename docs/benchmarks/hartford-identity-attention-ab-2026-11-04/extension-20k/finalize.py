"""Audit both batches and render the head-to-head precision comparison."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from extension import GAMES, INDEX, SEED
from manage import BENCH, HERE, extension_command, read, save, ssh


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    samples = [b['summary'] for b in result['batches']] + [result['summary']]
    labels = ['Original 10,000', 'Fresh 20,000', 'Combined 30,000']
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor='white')
    fig.subplots_adjust(left=.23, right=.95, top=.77, bottom=.29)
    fig.text(.045, .93, 'Hartford attention vs. identity control', fontsize=18, weight='bold')
    fig.text(.045, .845, 'Attention score, counting draws as half a win', fontsize=11, color='#52606d')
    for y, sample in enumerate(samples):
        point = sample['score']
        lo, hi = sample['score_ci95']
        ax.errorbar(point, y, xerr=[[point-lo], [hi-point]], fmt='o', capsize=5,
                    color='#1768ac' if y == 1 else '#526b7c', markersize=7)
        ax.annotate(f'{point:.2%} ({lo:.2%}–{hi:.2%})', (point, y),
                    xytext=(0, 11), textcoords='offset points', ha='center', fontsize=10)
    ax.axvline(.5, ls='--', color='#7b8794', zorder=0)
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.6, -.65)
    ax.set_xlim(min(.5, *(s['score_ci95'][0] for s in samples))-.006,
                max(.5, *(s['score_ci95'][1] for s in samples))+.006)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xlabel('Attention score')
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.045, .13, '95% Hoeffding intervals. The combined interval is nominal because the extension followed the first result.',
             fontsize=9, color='#52606d')
    fig.text(.045, .07, 'The fresh batch uses the repaired inference transport. Both batches use the same frozen checkpoints.',
             fontsize=9, color='#52606d')
    for fmt in ('png', 'svg'):
        fig.savefig(output / ('head-to-head.' + fmt), dpi=170, bbox_inches='tight')
    plt.close(fig)


def main():
    launch_path = HERE / 'launch.json'
    launch = read(launch_path)
    prior = read(BENCH / 'completion.json')
    for name, digest in prior['artifact_sha256'].items():
        if sha(BENCH / name) != digest:
            raise ValueError('Original local result artifact changed: ' + name)
    completion = HERE / 'completion.json'
    if completion.exists():
        existing = read(completion)
        if (existing['launch_sha256'] != sha(launch_path)
                or any(sha(HERE / p) != h for p, h in existing['artifact_sha256'].items())):
            raise ValueError('Existing combined result artifact changed')
        print(json.dumps(existing, indent=2))
        return
    value = json.loads(ssh(launch, extension_command(launch, 'audit'), timeout=420))
    audit, result = value['audit'], value['result']
    payload = base64.b64decode(value.pop('games_gzip_b64'), validate=True)
    if (audit.get('passed') is not True or audit['guard_exit_code'] != 0
            or audit['games'] != 30000 or audit['additional_games'] != GAMES
            or hashlib.sha256(payload).hexdigest() != audit['games_gzip_sha256']):
        raise ValueError('Combined audit or fetched evidence failed')
    rows = json.loads(gzip.decompress(payload))
    expected_ids = set(range(10000)) | set(range(INDEX, INDEX + GAMES))
    expected_seeds = set(range(562611040000, 562611050000)) | set(range(SEED, SEED + GAMES))
    if (len(rows) != 30000 or {r['index'] for r in rows} != expected_ids
            or {r['seed'] for r in rows} != expected_seeds):
        raise ValueError('Fetched rows are missing, repeated, or from another evaluation')
    output = HERE / 'combined-30k'
    if output.exists():
        raise FileExistsError('Inspect the existing combined output before writing')
    with tempfile.TemporaryDirectory(prefix='attention-combined-', dir=HERE) as stage:
        path = Path(stage) / 'artifacts'
        path.mkdir()
        for name in ('audit', 'result', 'manifests'):
            save(path / (name + '.json'), value[name])
        (path / 'games.json.gz').write_bytes(payload)
        plot(result, path)
        path.rename(output)
    metadata = dict(status='complete', games=30000, additional_games=GAMES,
        completed_at=audit['completed_at'], launch_sha256=sha(launch_path),
        artifact_sha256={str(p.relative_to(HERE)): sha(p) for p in output.iterdir()},
        batches=[{k: b['summary'][k] for k in ('games','wins','losses','draws','score','score_ci95',
                                            'adjudication_reasons')} for b in result['batches']],
        combined={k: result['summary'][k] for k in ('games','wins','losses','draws','score','score_ci95',
                                                   'adjudication_reasons')})
    save(completion, metadata)
    print(json.dumps(metadata, indent=2))


if __name__=='__main__':main()
