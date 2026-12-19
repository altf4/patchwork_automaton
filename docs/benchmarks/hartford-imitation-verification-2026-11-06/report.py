"""Render the fixed ten-deck imitation diagnostic from fetched evidence only."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

VERSION = 'hartford-imitation-verification-report-v1'
BOOTSTRAP_SEED = 762611060000
BOOTSTRAP_RESAMPLES = 4000
INPUTS = ('training-complete.json', 'dataset.json',
          'evaluation-initial/result.json', 'evaluation-final/result.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_once(path, payload):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Refusing to change existing report artifact: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def outcomes(rows):
    wins = sum(bool(r['learner_won']) for r in rows)
    draws = sum(bool(r['draw']) for r in rows)
    n = len(rows)
    if not n:
        raise ValueError('An evaluation group is empty')
    adjudications = dict(Counter(r.get('reason', 'unspecified') for r in rows if r.get('adjudicated')))
    score = (wins + draws / 2) / n
    radius = math.sqrt(math.log(40) / (2 * n))
    return dict(games=n, wins=wins, losses=n - wins - draws, draws=draws,
                score=score, score_ci95=[max(0., score - radius), min(1., score + radius)],
                score_ci95_method='Hoeffding bound for independent scores in [0,1]',
                adjudications=adjudications, adjudicated_games=sum(adjudications.values()))


def paired_change(initial, final, seed):
    def score(row):
        return .5 if row['draw'] else float(row['learner_won'])
    delta = np.asarray([score(b) - score(a) for a, b in zip(initial, final)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(0, len(delta), size=(BOOTSTRAP_RESAMPLES, len(delta)))].mean(axis=1)
    return dict(pairs=len(delta), difference=float(delta.mean()),
                ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                improved_pairs=int(np.sum(delta > 0)), worsened_pairs=int(np.sum(delta < 0)),
                unchanged_pairs=int(np.sum(delta == 0)), resamples=BOOTSTRAP_RESAMPLES,
                seed=seed, method='paired attempted-game empirical percentile bootstrap; nominal pointwise 95%')


def validate(training, dataset, initial, final):
    if training['fixed_final_epoch'] != 5 or [e['epoch'] for e in training['epochs']] != list(range(1, 6)):
        raise ValueError('Expected the five fixed main-run epochs, not acceptance or model selection')
    if training['critic_before'] != training['critic_after'] or not training['original_optimizers_untouched']:
        raise ValueError('Critic or original optimizer preservation failed')
    decks = tuple(training['initial']['decks'])
    if len(decks) != 10 or set(training['epochs'][-1]['validation']['decks']) != set(decks):
        raise ValueError('Expected held-out choices for all ten decks')
    partitions = Counter(r['partition'] for r in dataset['games'])
    if partitions != {'training': 1600, 'validation': 400}:
        raise ValueError('Expected the fixed 1600/400 whole-game split')
    if len({r['index'] for r in dataset['games']}) != 2000:
        raise ValueError('Duplicate teacher game identity')
    before = sorted(initial['games'], key=lambda r: r['index'])
    after = sorted(final['games'], key=lambda r: r['index'])
    if len(before) != 400 or len(after) != 400 or [r['index'] for r in before] != list(range(400)):
        raise ValueError('Expected 400 paired before/after games')
    schedule_keys = ('index', 'seed', 'decks', 'learner_deck', 'opponent_deck',
                     'learner_seat', 'starting_player', 'deck_catalog', 'partition', 'opponent_kind')
    for a, b in zip(before, after):
        if any(a[k] != b[k] for k in schedule_keys):
            raise ValueError('Before/after evaluation schedule identities differ')
        for row in (a, b):
            winner = row['winner_seat']
            if row.get('status') not in ('win', 'loss', 'draw') or row.get('trajectories') != []:
                raise ValueError('Invalid evaluation outcome')
            if row['draw'] is not (winner is None) or row['learner_won'] is not (winner == row['learner_seat']):
                raise ValueError('Inconsistent focal outcome')
    strata = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player']) for r in before)
    if len(strata) != 400 or set(strata.values()) != {1} or set(r['learner_deck'] for r in before) != set(decks):
        raise ValueError('Evaluation is not the fixed balanced 100-matchup/four-stratum design')
    if set(r['seed'] for r in before) & set(r['seed'] for r in dataset['games']):
        raise ValueError('Teacher and evaluation seed overlap')
    for supplied, rows in ((initial, before), (final, after)):
        actual = outcomes(rows)
        for key in ('games', 'wins', 'losses', 'draws', 'score', 'adjudicated_games'):
            if supplied['overall'][key] != actual[key]:
                raise ValueError(f'Published evaluation aggregate differs: {key}')
    return decks, before, after


def percent(value):
    return f'{100 * value:.2f}%'


def label(deck):
    return deck.replace('-', ' ').title()


def markdown(summary, training, dataset):
    start, end = training['initial'], training['epochs'][-1]['validation']
    lines = ['# Ten-deck imitation verification', '',
        'The mature compact identity actor starts at lineage 210 / 450,000-game exposure. '
        'The diagnostic uses fresh supervised Adam (learning rate 0.0003), five fixed epochs, '
        '512-decision minibatches and gradient norm cap 1. The critic is byte-exact and the '
        'original PPO optimizers and checkpoint remain untouched.', '',
        f'Teacher data: 2,000 attempted games, with 1,600 training '
        f'({dataset["partitions"]["training"]["samples"]:,} choice labels) and 400 whole-game holdouts '
        f'({dataset["partitions"]["validation"]["samples"]:,} labels). Both seats stay in one split. '
        'Only decisions with at least two model candidates contribute labels. '
        'The evaluation uses the same 400 schedule/seed pairs before and after, against the scripts at temperature 1.', '',
        '## Held-out imitation', '',
        '| Metric | Before | Epoch 5 |', '|---|---:|---:|',
        f'| Cross entropy | {start["overall"]["cross_entropy"]:.6f} | {end["overall"]["cross_entropy"]:.6f} |',
        f'| Exact action accuracy | {percent(start["overall"]["accuracy"])} | {percent(end["overall"]["accuracy"])} |',
        f'| Non-Pass exact accuracy | {percent(start["non_pass"]["accuracy"])} | {percent(end["non_pass"]["accuracy"])} |',
        f'| Macro action-kind accuracy | {percent(start["macro_action_kind_accuracy"])} | {percent(end["macro_action_kind_accuracy"])} |', '',
        'Exact accuracy uses the teacher-selected candidate, including arbitrary ties between legal equivalents. '
        'Macro accuracy gives each observed action kind equal weight; it does not give each deck equal weight.', '',
        '| Deck | Held-out choices | CE before | CE after | Exact before | Exact after |',
        '|---|---:|---:|---:|---:|---:|']
    for d in summary['deck_ids']:
        a, b = start['decks'][d], end['decks'][d]
        lines.append(f'| {label(d)} | {a["samples"]:,} | {a["cross_entropy"]:.5f} | {b["cross_entropy"]:.5f} | {percent(a["accuracy"])} | {percent(b["accuracy"])} |')
    lines += ['', '## Before/after arena', '',
        'Wins and losses are from the learned actor’s seat; draws score one half. '
        'Individual score intervals below are conservative pointwise 95% Hoeffding bounds.', '',
        '| Group | Before W/L/D | Before score [95% bound] | After W/L/D | After score [95% bound] | Paired change [nominal 95%] | Adjudications before/after |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, group in [('All decks', summary['arena']['overall'])] + [(label(d), summary['arena']['decks'][d]) for d in summary['deck_ids']]:
        a, b, delta = group['initial'], group['final'], group['paired_change']
        def stats(x):
            return f'{x["wins"]}/{x["losses"]}/{x["draws"]}', f'{percent(x["score"])} [{percent(x["score_ci95"][0])}, {percent(x["score_ci95"][1])}]'
        aw, ar = stats(a); bw, br = stats(b)
        change = f'{100 * delta["difference"]:+.2f} pp [{100 * delta["ci95"][0]:+.2f}, {100 * delta["ci95"][1]:+.2f}]'
        lines.append(f'| {name} | {aw} | {ar} | {bw} | {br} | {change} | {a["adjudicated_games"]}/{b["adjudicated_games"]} |')
    lines += ['', 'The paired difference resamples complete before/after attempted-game pairs 4,000 times '
        f'(overall RNG seed {BOOTSTRAP_SEED}; deck seeds increment by deck index). It preserves pairing, '
        'but resamples the empirical mix of schedule cells. With one game per cell, these are nominal '
        'pointwise intervals, not a claim of simultaneous coverage or an estimate of training-seed variation.', '',
        f'Teacher adjudications: `{json.dumps(dataset.get("adjudications", {}), sort_keys=True)}`. '
        f'Arena before: `{json.dumps(summary["arena"]["overall"]["initial"]["adjudications"], sort_keys=True)}`; '
        f'after: `{json.dumps(summary["arena"]["overall"]["final"]["adjudications"], sort_keys=True)}`.', '',
        '## Costs and interpretation', '',
        f'Final teacher collection/resume invocation: {summary["costs_seconds"]["teacher_collection_last_invocation"]:.1f} s. '
        f'Supervised epochs (excluding packing and held-out evaluation): {summary["costs_seconds"]["supervised_epochs"]:.1f} s. '
        f'Arena before/after: {summary["costs_seconds"]["evaluation_initial"]:.1f} / {summary["costs_seconds"]["evaluation_final"]:.1f} s.', '',
        'The collection duration comes from the final invocation recorded in dataset.json. '
        'It excludes earlier collection attempts, stopped intervals and recovery work; it is not '
        'cumulative collection time or total experiment runtime. Earlier successful games are reused, '
        'with their original attempt and recovery evidence preserved.', '',
        'These teachers are deterministic, deck-aware scripts, not established optimal experts. '
        'They use simple deployment, target and approximate combat heuristics. Better held-out imitation '
        'demonstrates learnability on teacher-visited states with this supervised optimizer. It does not '
        'identify which component of PPO limits progress, show that the scripts are stronger than the starting '
        'agent, or establish generalization to unseen decks. A model can imitate a weaker teacher more closely '
        'and lose game strength. The small arena is a secondary behavioral check.', '',
        f'Parent policy SHA256: `{training["parent_sha256"]}`.', '',
        '[Learning figure](learning.png) · [Vector figure](learning.svg) · [Machine-readable summary](summary.json)', '']
    return '\n'.join(lines)


def plot(path, training, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt'] = VERSION
    history = training['epochs']
    metrics = [training['initial']] + [e['validation'] for e in history]
    x = np.arange(6)
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(x, [m['overall']['cross_entropy'] for m in metrics], 'o-', label='Held-out')
    ax.plot(x[1:], [e['training_cross_entropy'] for e in history], 'o--', label='Training (during epoch)')
    ax.set(title='Legal-action cross entropy', xlabel='Fixed supervised epoch', ylabel='Nats', xticks=x)
    ax.legend(); ax.grid(alpha=.2)
    ax = axes[0, 1]
    for title, values in [('Exact', [m['overall']['accuracy'] for m in metrics]),
                          ('Non-Pass', [m['non_pass']['accuracy'] for m in metrics]),
                          ('Macro action-kind', [m['macro_action_kind_accuracy'] for m in metrics])]:
        ax.plot(x, np.asarray(values) * 100, 'o-', label=title)
    ax.set(title='Held-out action learning', xlabel='Fixed supervised epoch', ylabel='Accuracy (%)', xticks=x, ylim=(0, 100))
    ax.legend(); ax.grid(alpha=.2)
    decks = summary['deck_ids']
    y = np.arange(len(decks))
    ax = axes[1, 0]
    ax.barh(y - .18, [metrics[0]['decks'][d]['accuracy'] * 100 for d in decks], height=.35, label='Before')
    ax.barh(y + .18, [metrics[-1]['decks'][d]['accuracy'] * 100 for d in decks], height=.35, label='Epoch 5')
    ax.set(title='Held-out exact accuracy by deck', xlabel='Accuracy (%)', yticks=y,
           yticklabels=[label(d) for d in decks], xlim=(0, 100))
    ax.invert_yaxis(); ax.legend(); ax.grid(axis='x', alpha=.2)
    ax = axes[1, 1]
    groups = [('All decks', summary['arena']['overall'])] + [(label(d), summary['arena']['decks'][d]) for d in decks]
    for i, (_, group) in enumerate(groups):
        row = group['paired_change']; value = 100 * row['difference']; low, high = np.asarray(row['ci95']) * 100
        ax.plot([low, high], [i, i], color='#7c3aed' if i == 0 else '#64748b', linewidth=2)
        ax.scatter([value], [i], color='#7c3aed' if i == 0 else '#0f172a', s=45 if i == 0 else 25, zorder=3)
    ax.axvline(0, color='#888', linestyle='--', linewidth=1)
    ax.set(title='Arena score change after imitation', xlabel='Percentage points; nominal paired 95% bootstrap',
           yticks=np.arange(len(groups)), yticklabels=[name for name, _ in groups])
    ax.invert_yaxis(); ax.grid(axis='x', alpha=.2)
    figure.suptitle('Ten-deck imitation verification · mature identity checkpoint (450K exposure)', fontsize=15)
    figure.savefig(path / 'learning.png', dpi=150, metadata={'Software': VERSION})
    figure.savefig(path / 'learning.svg', metadata={'Date': None, 'Creator': VERSION})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).parent / 'evidence' / 'results-v1')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'analysis')
    args = parser.parse_args()
    root = args.input
    if not (root / INPUTS[0]).exists() and (root / 'results-v1').is_dir():
        root /= 'results-v1'
    input_hashes = {name: digest(root / name) for name in INPUTS}
    source_hash = digest(__file__)
    existing = args.output / 'summary.json'
    if existing.exists():
        old = json.loads(existing.read_text())
        if old.get('input_sha256') != input_hashes or old.get('report_source_sha256') != source_hash:
            raise ValueError('Existing report was generated from different evidence or report source')
        for name, expected in old['report_artifact_sha256'].items():
            if digest(args.output / name) != expected:
                raise ValueError('Existing report artifact changed: ' + name)
        print(json.dumps(dict(status='verified-existing', output=str(args.output))))
        return
    training, dataset, initial, final = [json.loads((root / name).read_text()) for name in INPUTS]
    decks, before, after = validate(training, dataset, initial, final)
    def group(a, b, seed):
        return dict(initial=outcomes(a), final=outcomes(b), paired_change=paired_change(a, b, seed))
    arena = dict(overall=group(before, after, BOOTSTRAP_SEED),
        decks={d: group([r for r in before if r['learner_deck'] == d],
                        [r for r in after if r['learner_deck'] == d], BOOTSTRAP_SEED + i + 1)
               for i, d in enumerate(decks)})
    summary = dict(version=VERSION, input_sha256=input_hashes, report_source_sha256=source_hash,
        parent_policy_sha256=training['parent_sha256'], parent_exposure_games=450000,
        deck_ids=list(decks), dataset_partitions=dataset['partitions'],
        teacher_adjudications=dataset.get('adjudications', {}),
        imitation=dict(initial=training['initial'], final=training['epochs'][-1]['validation'],
                       epochs=training['epochs'], final_epoch=5), arena=arena,
        critic_unchanged=True, supervised_optimizer=training['supervised_optimizer'],
        costs_seconds=dict(teacher_collection_last_invocation=dataset['seconds'],
            supervised_epochs=sum(e['seconds'] for e in training['epochs']),
            evaluation_initial=initial['seconds'], evaluation_final=final['seconds']),
        cost_scope=dict(teacher_collection_last_invocation='Final collection/resume invocation only; excludes previous attempts, stopped intervals and recovery work; not cumulative collection or total runtime.'),
        limitations=['Scripted teachers are not established experts.',
            'Teacher-state action learning and learner-state game performance are different measurements.',
            'Fresh supervised Adam differs from the original PPO optimizers.',
            'This supervised diagnostic does not identify the cause of the PPO learning plateau.',
            'Nominal paired empirical bootstrap describes game sampling for fixed checkpoints only.',
            'No training-seed, simultaneous-coverage or unseen-deck claim.'])
    with tempfile.TemporaryDirectory(prefix='hartford-imitation-report-') as temp:
        temp = Path(temp)
        plot(temp, training, summary)
        report = markdown(summary, training, dataset).encode()
        artifacts = {'report.md': report, 'learning.png': (temp / 'learning.png').read_bytes(),
                     'learning.svg': (temp / 'learning.svg').read_bytes()}
        # Compare every existing artifact before writing any new one.
        for name, payload in artifacts.items():
            path = args.output / name
            if path.exists() and path.read_bytes() != payload:
                raise ValueError(f'Refusing to change existing report artifact: {path}')
        for name, payload in artifacts.items():
            save_once(args.output / name, payload)
        summary['report_artifact_sha256'] = {name: hashlib.sha256(payload).hexdigest() for name, payload in artifacts.items()}
        save_once(existing, encoded(summary))
    print(json.dumps(dict(status='created', output=str(args.output), arena=arena['overall']), allow_nan=False))


if __name__ == '__main__':
    main()
