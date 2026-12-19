"""Render the completed comparative-action credit diagnostic, without fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EPOCHS = (0, 1, 5, 10, 20)
BRANCHES = ('counterfactual', 'anchor')
REASONS = ('terminal', 'turn_limit', 'decision_limit', 'wall_clock_timeout')
SEED = 842611060000


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)


def interval(values, seed):
    values = np.asarray(values, np.float64)
    draws = np.random.default_rng(seed).integers(len(values), size=(4000, len(values)))
    return float(values.mean()), np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()


def validate_result(result):
    """Recompute report estimands from roots; remote artifact audit is separate."""
    require(result['passed'] and result['status'] in ('complete', 'insufficient_coverage')
            and result['production_updates'] == 0, 'Analysis did not pass')
    require(result['eta'] == 1. and result['replicates_per_bank'] == 16, 'Label protocol differs')
    fitted = result['status'] == 'complete'
    roots = result['roots']
    require(len({r['root_id'] for r in roots}) == len(roots), 'Duplicated analysis root')
    for row in roots:
        p = np.asarray(row['pi0']); q = {}
        require(2 <= len(p) <= 4 and np.isfinite(p).all() and np.all(p >= 0), 'Invalid parent probabilities')
        equal(p.sum(), 1.)
        adjudications = 0
        for bank in ('discovery', 'validation'):
            scores = np.asarray(row[bank+'_scores'], np.float64)
            require(scores.shape == (len(p), 16) and np.isin(scores, [0., .5, 1.]).all(), 'Invalid complete score bank')
            q[bank] = scores.mean(axis=1); equal(q[bank], row['q_'+bank])
            counts = row['action_adjudications'][bank]
            require([x['action_index'] for x in counts] == list(range(len(p))), 'Action adjudication inventory differs')
            for index, counts_row in enumerate(counts):
                require(counts_row['kind'] == row['actions'][index]['kind'] and counts_row['outcomes'] == 16,
                        'Action adjudication denominator differs')
                reasons = counts_row['reasons']
                require(set(reasons) == set(REASONS) and sum(reasons.values()) == 16
                        and all(type(v) is int and v >= 0 for v in reasons.values()), 'Completion reasons differ')
                require(counts_row['adjudicated'] == 16-reasons['terminal'], 'Adjudication total differs')
                require(counts_row['adjudicated'] <= int((scores[index] == .5).sum()), 'Non-draw adjudication')
                adjudications += counts_row['adjudicated']
        target = p*(1.+q['discovery']-p@q['discovery'])
        equal(target, row['target']); equal((target-p)@q['validation'], row['target_validation_gain'])
        equal((target-p)@q['discovery'], row['target_discovery_gain'])
        require(adjudications == row['adjudicated_outcomes'], 'Root adjudication total differs')
        gaps = [(q['discovery'][i]-q['discovery'][j], q['validation'][i]-q['validation'][j])
                for i in range(len(p)) for j in range(i)]
        require(row['action_gap_pairs'] == len(gaps)
                and row['action_gap_non_tied_pairs'] == sum(a != 0 and b != 0 for a, b in gaps)
                and row['action_gap_tied_pairs'] == sum(a == 0 or b == 0 for a, b in gaps), 'Gap tie denominators differ')
        if fitted:
            for branch in BRANCHES:
                require(sorted(map(int, row['models'][branch])) == list(EPOCHS), 'Fixed analysis checkpoints differ')
                for epoch in EPOCHS:
                    model = row['models'][branch][str(epoch)]; learned = np.asarray(model['probabilities'])
                    require(learned.shape == p.shape and np.isfinite(learned).all() and np.all(learned >= 0)
                            and np.isclose(learned.sum(), 1., atol=2e-6), 'Invalid fitted probabilities')
                    equal((learned-p)@q['validation'], model['validation_gain'])
            equal(row['models']['counterfactual']['20']['validation_gain']-row['models']['anchor']['20']['validation_gain'],
                  row['counterfactual_minus_anchor_validation_gain'])
    for si, split in enumerate(('training', 'validation')):
        group = [r for r in roots if r['partition'] == split]
        coverage = result['coverage'][split]
        require(coverage == dict(attempts=100, eligible=len(group), focal_decks=sorted({r['learner_deck'] for r in group})),
                'Root coverage denominator differs')
        if not group:
            require(split not in result['summaries'], 'Empty partition has estimates')
            continue
        contrasts = {'target_vs_parent': [r['target_validation_gain'] for r in group]}
        if fitted:
            contrasts.update(counterfactual_vs_parent=[r['models']['counterfactual']['20']['validation_gain'] for r in group],
                anchor_vs_parent=[r['models']['anchor']['20']['validation_gain'] for r in group],
                counterfactual_vs_anchor=[r['counterfactual_minus_anchor_validation_gain'] for r in group])
        for offset, (name, values) in enumerate(contrasts.items()):
            reported = result['summaries'][split]['contrasts'][name]
            expected_seed = SEED+100*si+offset
            require(reported['seed'] == expected_seed and reported['resamples'] == 4000
                    and reported['root_games'] == len(group), 'Root-game bootstrap protocol differs')
            mean, ci = interval(values, expected_seed)
            equal(mean, reported['mean']); equal(ci, reported['ci95'])
    require(fitted == all(c['eligible'] >= 60 and len(c['focal_decks']) == 10 for c in result['coverage'].values()),
            'Coverage decision differs')
    return fitted


def percent(value):
    return f'{100*value:+.3f}'


def contrast_text(value):
    lo, hi = value['ci95']
    return f"{percent(value['mean'])} [{percent(lo)}, {percent(hi)}]"


def interpretation(result):
    heldout = result['summaries'].get('validation', {}).get('contrasts', {})
    if 'target_vs_parent' not in heldout:
        return 'There were no eligible held-out roots, so this sample cannot estimate comparative-action signal.'
    target = heldout['target_vs_parent']['ci95']
    if target[0] > 0:
        signal = 'The discovery labels identify action differences that reproduce in the independently sampled validation continuations.'
    elif target[1] < 0:
        signal = 'The discovery target loses conditional score on the independent continuation bank; this sample does not support a useful action-credit target.'
    else:
        signal = 'The validation interval for the discovery target spans zero; useful action-credit signal is unresolved at this sample size.'
    if result['status'] != 'complete':
        return signal+' Coverage was below the fixed admission requirement, so both disposable fits were skipped.'
    fitted = heldout['counterfactual_vs_anchor']['ci95']
    if fitted[0] > 0:
        learning = 'The counterfactual fit improves held-out one-action utility over the matched anchor fit.'
    elif fitted[1] < 0:
        learning = 'The counterfactual fit has lower held-out one-action utility than the matched anchor fit.'
    else:
        learning = 'The fitted counterfactual-versus-anchor interval spans zero; transfer of these labels to held-out roots is unresolved.'
    return signal+' '+learning+' These are conditional one-action utility comparisons, not deployed-policy win rates.'


def render(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    groups = {split:[r for r in result['roots'] if r['partition'] == split] for split in ('training', 'validation')}
    colors = {'training':'#2673a6', 'validation':'#d27b2c', 'counterfactual':'#2673a6', 'anchor':'#a3679d'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for split, group in groups.items():
        if not group: continue
        qd = [q for r in group for q in r['q_discovery']]; qv = [q for r in group for q in r['q_validation']]
        axes[0].scatter(qd, qv, s=17, alpha=.4, color=colors[split], label=split)
        gaps = [(r['q_discovery'][i]-r['q_discovery'][j], r['q_validation'][i]-r['q_validation'][j])
                for r in group for i in range(len(r['pi0'])) for j in range(i)]
        if gaps: axes[1].scatter(*zip(*gaps), s=17, alpha=.4, color=colors[split], label=split)
    axes[0].plot([0,1],[0,1], '--', color='#777777', linewidth=1)
    axes[0].set(xlabel='Discovery action score', ylabel='Validation action score', title='Replicated conditional values', xlim=(-.03,1.03), ylim=(-.03,1.03))
    axes[1].axhline(0, color='#aaaaaa', linewidth=.8); axes[1].axvline(0, color='#aaaaaa', linewidth=.8)
    axes[1].set(xlabel='Discovery action-pair gap', ylabel='Validation action-pair gap', title='Action differences, including ties', xlim=(-1.03,1.03), ylim=(-1.03,1.03))
    if result['roots']: axes[0].legend(frameon=False); axes[1].legend(frameon=False)
    kinds = sorted({a['kind'] for r in result['roots'] for a in r['actions']})
    for bank_index, bank in enumerate(('discovery', 'validation')):
        counts = [[c for r in result['roots'] for c in r['action_adjudications'][bank] if c['kind'] == kind] for kind in kinds]
        rates = [100*sum(x['adjudicated'] for x in group)/sum(x['outcomes'] for x in group) for group in counts]
        axes[2].barh(np.arange(len(kinds))+.33*(bank_index-.5), rates, height=.3, label=bank,
                     color=('#2673a6','#d27b2c')[bank_index])
    axes[2].set(yticks=np.arange(len(kinds)), yticklabels=kinds, xlabel='Adjudicated continuations (%)', title='Action-dependent limit draws')
    axes[2].set_xlim(left=0., right=max(1., axes[2].get_xlim()[1]))
    if kinds: axes[2].legend(frameon=False)
    else: axes[2].text(.5,.5,'No eligible roots',ha='center',transform=axes[2].transAxes)
    fig.suptitle('Comparative-action credit: label replication and truncation', fontsize=14)
    fig.text(.02,.015,'All actions and both banks retained. Repetitions vary policy RNG within a fixed hidden world; points are not independent root games.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.94))
    for extension in ('png','svg'): fig.savefig(output/f'credit-signal.{extension}',dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    if result['status'] == 'complete':
        for si, split in enumerate(('training','validation')):
            group = groups[split]; ax = axes[0,si]
            for branch in BRANCHES:
                means = [100*np.mean([r['models'][branch][str(epoch)]['validation_gain'] for r in group]) for epoch in EPOCHS]
                ax.plot(EPOCHS, means, 'o-', label=branch, color=colors[branch])
            target = result['summaries'][split]['contrasts']['target_vs_parent']['mean']
            ax.axhline(100*target, color='#479365', linestyle='--', label='Unfitted discovery target')
            ax.axhline(0,color='#888888',linewidth=.8); ax.set(xticks=EPOCHS,xlabel='Fixed epoch',ylabel='Score gain vs parent (percentage points)',title=f'{split.title()} roots: independent-bank utility')
            ax.legend(frameon=False,fontsize=9)
        for split, group in groups.items():
            for branch in BRANCHES:
                values = [np.mean([r['models'][branch][str(epoch)]['soft_cross_entropy'] for r in group]) for epoch in EPOCHS]
                axes[1,0].plot(EPOCHS,values, 'o-' if split=='training' else 's--',color=colors[branch],label=f'{branch} / {split}')
        axes[1,0].set(xticks=EPOCHS,xlabel='Fixed epoch',ylabel='CE against discovery target (nats)',title='Target fitting and held-out transfer')
        axes[1,0].legend(frameon=False,fontsize=9)
    else:
        for ax in (axes[0,0],axes[0,1],axes[1,0]):
            ax.axis('off');ax.text(.5,.5,'Fits skipped: insufficient root coverage\nNo model or optimizer updates',ha='center',va='center',transform=ax.transAxes)
    heldout = result['summaries'].get('validation',{}).get('contrasts',{})
    names = list(heldout)
    for i,name in enumerate(names):
        value=heldout[name]; mean=100*value['mean'];lo,hi=100*np.asarray(value['ci95'])
        axes[1,1].hlines(i,lo,hi,color='#2673a6')
        axes[1,1].vlines([lo,hi],i-.045,i+.045,color='#2673a6')
        axes[1,1].plot(mean,i,'o',color='#2673a6')
    axes[1,1].axvline(0,color='#888888',linewidth=.8)
    axes[1,1].set(yticks=range(len(names)),yticklabels=[n.replace('_',' ') for n in names],xlabel='Score difference (percentage points)',title='Held-out root contrasts: fixed epoch 20')
    if not names:axes[1,1].text(.5,.5,'No eligible held-out roots',ha='center',transform=axes[1,1].transAxes)
    fig.suptitle('Can comparative-action labels support learning?',fontsize=14)
    fig.text(.02,.012,'Utility changes one root action, then uses the fixed parent. Bounds: nominal pointwise 95%, 4,000 whole-rootgame bootstrap samples.',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95))
    for extension in ('png','svg'):fig.savefig(output/f'learning.{extension}',dpi=160)
    plt.close(fig)


def prose(result):
    lines=['# Hartford comparative-action credit diagnostic','',interpretation(result),'',
        'Scores count wins as 1, draws as 0.5 and losses as 0. Differences below are score percentage points; bounds are nominal pointwise 95% whole-rootgame bootstrap intervals.','',
        '| Root partition | Eligible / attempted | Missing eligible roots | Focal decks represented |',
        '|---|---:|---:|---:|']
    for split,c in result['coverage'].items():lines.append(f"| {split} | {c['eligible']} / {c['attempts']} | {c['attempts']-c['eligible']} | {len(c['focal_decks'])} / 10 |")
    lines += ['', '| Contrast | Training roots | Held-out roots |','|---|---:|---:|']
    names=list(dict.fromkeys(k for s in result['summaries'].values() for k in s['contrasts']))
    for name in names:
        values=[contrast_text(result['summaries'][s]['contrasts'][name]) if name in result['summaries'].get(s,{}).get('contrasts',{}) else 'Unavailable' for s in ('training','validation')]
        lines.append(f"| {name.replace('_',' ')} | {values[0]} | {values[1]} |")
    lines += ['','The primary comparison is counterfactual versus anchor on held-out root games at the fixed final epoch 20. The unfitted target comparison tests reproducibility of the discovery action differences independently of fitting. The anchor restores the same inherited Adam state and controls for momentum-driven movement.','',
        '| Root partition | Non-tied sign agreement | Non-tied / all action pairs | Roots contributing sign agreement / eligible | Limit draws / all continuations |',
        '|---|---:|---:|---:|---:|']
    for split,s in result['summaries'].items():
        d=s['gap_sign_denominators'];agreement=s['non_tied_gap_sign_agreement']
        text='Unavailable' if agreement is None else f'{100*agreement:.1f}%'
        lines.append(f"| {split} | {text} | {d['non_tied_pairs']} / {d['all_pairs']} | {d['roots_with_non_tied_pairs']} / {d['all_root_games']} | {s['adjudicated_outcomes']} / {s['outcomes']} |")
    lines += ['','Sign agreement averages within root and then equally across roots with non-tied pairs. Tied pairs are shown in the denominator and remain in every utility estimate.','',
        '| Root partition / action kind / bank | Candidates | Adjudicated / outcomes | Turn cap | Decision cap | Wall deadline |',
        '|---|---:|---:|---:|---:|---:|']
    for split,s in result['summaries'].items():
        for kind,k in s['action_kinds'].items():
            for bank,b in k['banks'].items():
                r=b['reasons'];lines.append(f"| {split} / {kind} / {bank} | {k['candidate_count']} | {b['adjudicated']} / {b['outcomes']} | {r['turn_limit']} | {r['decision_limit']} | {r['wall_clock_timeout']} |")
    if result['status']=='complete':
        lines += ['','| Fit | Adam steps | Elapsed seconds | Gradient norm mean | Clipped steps | Critic and critic Adam |','|---|---:|---:|---:|---:|---|']
        for name,fit in result['fits'].items():lines.append(f"| {name} | {fit['actor_steps']} | {fit['elapsed_seconds']:.1f} | {fit['gradient_norm_mean']:.5g} | {100*fit['global_clip_fraction']:.1f}% | Exact |")
        lines += ['','| Root partition / fit | Initial → final CE against discovery target | Initial → final parent KL | Initial → final entropy |','|---|---:|---:|---:|']
        for split in ('training','validation'):
            rows=[r for r in result['roots'] if r['partition']==split]
            for name in BRANCHES:
                cells=[]
                for metric in ('soft_cross_entropy','parent_kl','entropy'):
                    values=[np.mean([r['models'][name][str(epoch)][metric] for r in rows]) for epoch in (0,20)]
                    cells.append(f'{values[0]:.6f} → {values[1]:.6f}')
                lines.append(f"| {split} / {name} | {' | '.join(cells)} |")
        lines += ['','Both branches restored the exact same parent model, both Adam states/counters, learning rates and trainer RNG. They used matched minibatch orders, twenty actor-only soft-CE epochs and no holdout model selection. The gradient identity check used its preregistered mixed absolute/relative bound, including a null-signal regime. No production update occurred.']
    lines += ['','These roots condition on a single sampled hidden world and deck order. Discovery and validation repetitions have separate policy RNG streams; they do not resample hidden worlds. Model features contain only the acting player’s ordinary observation. Linear targets avoid choosing a clairvoyant hard winner, but these are not belief-averaged action values.','',
        'The utility estimate changes only the selected root action and then returns to the parent continuation policy. It does not establish the full-game strength of deploying a fitted model at every decision. Eligibility is fixed and observable; missing roots are not replaced. Adjudicated draws are retained and may distort action labels. One parent, one root sample and one fit per target do not measure training-seed variation, simultaneous coverage or unseen-deck generalization.','',
        '[Label replication and adjudications](credit-signal.png) · [Fixed-epoch learning](learning.png) · [Report audit](report-summary.json)','']
    return '\n'.join(lines)


def report(input_path, output):
    input_path=Path(input_path).resolve();output=Path(output).resolve();result=read(input_path)
    validate_result(result)
    summary_path=output/'report-summary.json'
    if output.exists():
        require(summary_path.is_file(),'Existing incomplete report must be preserved; use an explicit reviewed recovery')
        saved=read(summary_path)
        require(saved['input_sha256']==sha(input_path) and saved['report_source_sha256']==sha(__file__),'Completed report input/source changed')
        for name,digest in saved['artifacts'].items():require(sha(output/name)==digest,'Completed report artifact changed')
        print(json.dumps(dict(status='verified_existing',summary=str(summary_path))));return saved
    output.mkdir(parents=True)
    render(result,output)
    (output/'report.md').write_text(prose(result))
    names=('credit-signal.png','credit-signal.svg','learning.png','learning.svg','report.md')
    summary=dict(status='complete',result_status=result['status'],passed=True,input_path=str(input_path),input_sha256=sha(input_path),
        report_source_sha256=sha(__file__),report_estimands_independently_recomputed=True,remote_preservation_audit='Separate audit.py result required',
        coverage=result['coverage'],contrasts={s:v['contrasts'] for s,v in result['summaries'].items()},interpretation=interpretation(result),
        artifacts={name:sha(output/name) for name in names})
    with summary_path.open('x') as stream:json.dump(summary,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='complete',summary=str(summary_path))));return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report(args.input,args.output)


if __name__=='__main__':main()
