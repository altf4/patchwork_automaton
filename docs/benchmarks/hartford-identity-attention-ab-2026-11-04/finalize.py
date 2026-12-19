"""Audit and graph three authorized 10,000-game endpoints; never launch games."""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

BASE = Path(__file__).resolve().parent


def plot(result, output):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/compact-ppo-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    labels = {'mono-green-landfall': 'Mono-green landfall', 'izzet-prowess': 'Izzet prowess',
        'bw-lifegain': 'BW lifegain', 'dimir-midrange': 'Dimir midrange',
        'four-color-control': 'Four-color control', 'jund-sacrifice': 'Jund sacrifice',
        'izzet-spellementals': 'Izzet spellementals', 'jeskai-artifacts': 'Jeskai artifacts',
        'mardu-discard': 'Mardu discard', 'bant-airbending': 'Bant airbending'}
    names = {'attention': 'Attention', 'control': 'Identity control', 'parent': 'Frozen starting agent'}
    focal, opponent = names[result['focal']], names[result['opponent']]
    summary = result['summary']
    fig = plt.figure(figsize=(14, 8.6), facecolor='white')
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.65], left=.13, right=.95,
                           top=.79, bottom=.30, wspace=.48)
    ax, heat = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    fig.suptitle(f'{focal} vs {opponent}', x=.04, y=.97,
                 ha='left', fontsize=21, fontweight='bold')
    games = result['games']
    fig.text(.04, .905, f'{games:,} games · 100 ordered Hartford matchups · {games // 100} games per matchup',
             color='#52606d', fontsize=12)
    groups = [summary, summary['on_play'], summary['on_draw']]
    values = np.array([v['score'] for v in groups]) * 100
    ci = np.array([v['score_ci95'] for v in groups]) * 100
    ax.barh(range(3), values, height=.55, color=['#1768ac', '#529dc5', '#529dc5'])
    ax.errorbar(values, range(3), xerr=[values-ci[:, 0], ci[:, 1]-values],
                fmt='none', ecolor='#243b53', capsize=4)
    ax.set_yticks(range(3), ['Overall', 'On the play', 'On the draw'])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.axvline(50, ls='--', color='#7b8794')
    ax.set_xlabel(f'{focal} score')
    ax.set_title('Wins + half draws')
    for i, value in enumerate(values):
        ax.text(min(value+4, 89), i, f'{value:.1f}%', va='center', fontweight='bold')
    decks = summary['deck_ids']
    matrix = np.array(summary['score_matrix']) * 100
    image = heat.imshow(matrix, vmin=0, vmax=100, cmap='RdBu')
    heat.set_xticks(range(10), [labels.get(d, d) for d in decks], rotation=50, ha='right', fontsize=8)
    heat.set_yticks(range(10), [labels.get(d, d) for d in decks], fontsize=8)
    heat.set_xlabel(f'{opponent} deck')
    heat.set_ylabel(f'{focal} deck')
    heat.set_title('Score by deck matchup')
    for i in range(10):
        for j in range(10):
            heat.text(j, i, f'{matrix[i,j]:.0f}', ha='center', va='center', fontsize=7,
                      color='white' if matrix[i,j] < 25 or matrix[i,j] > 75 else '#172b4d')
    bar = fig.colorbar(image, ax=heat, fraction=.045, pad=.03)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.text(.04, .12, 'Each trained branch: same starting outputs, inherited optimizer/RNG state + 50K games; parent stays frozen.', color='#52606d')
    fig.text(.04, .075, '95% error bars: conservative Hoeffding bounds. Draws score one half; dashed line marks 50% parity.', color='#52606d')
    fig.text(.04, .03, 'One training run per recipe. Each duel measures relative strength; it does not establish unseen-opponent generalization.', color='#52606d')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(output / ('head-to-head.' + ext), dpi=170, bbox_inches='tight', pad_inches=.2)
    plt.close(fig)



def plot_comparisons(results, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    comparisons = ('head-to-head', 'control-vs-parent', 'attention-vs-parent')
    labels = ('Attention vs identity control', 'Identity control vs starting agent', 'Attention vs starting agent')
    fig, ax = plt.subplots(figsize=(10.4, 5.4), facecolor='white')
    fig.subplots_adjust(left=.36, right=.95, bottom=.26, top=.79)
    for i, name in enumerate(comparisons):
        summary = results[name]['summary']
        score = summary['score']
        low, high = summary['score_ci95']
        ax.errorbar(score, i, xerr=[[score-low], [high-score]], fmt='o', capsize=5,
                    markersize=8, color='#1768ac' if i != 1 else '#597080')
        ax.annotate(f'{score:.2%} ({low:.2%}–{high:.2%})', (score,i), xytext=(0,13),
                    textcoords='offset points', ha='center', fontsize=10)
    ax.set_yticks(range(3), labels);ax.invert_yaxis()
    values=[s['summary']['score_ci95'] for s in results.values()]
    ax.set_xlim(max(0,min(.45,min(x[0] for x in values))-.015), min(1,max(.55,max(x[1] for x in values))+.015))
    ax.xaxis.set_major_formatter(PercentFormatter(1));ax.axvline(.5,color='#7b8794',ls='--')
    ax.set_xlabel('First agent’s score (wins + half draws)')
    ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Attention readout: final comparisons',fontsize=20,x=.05,y=.96,ha='left',fontweight='bold')
    fig.text(.05,.86,'10,000 games per comparison · balanced across 100 ordered Hartford matchups',fontsize=11,color='#52606d')
    fig.text(.05,.12,'95% conservative Hoeffding intervals are pointwise for each comparison, not simultaneous.',color='#52606d')
    fig.text(.05,.065,'One training run per architecture. Frozen-parent comparisons do not measure unseen-opponent generalization.',color='#52606d',fontsize=9)
    for ext in ('png','svg'):fig.savefig(Path(output)/('comparisons.'+ext),dpi=170,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def save_verified_panel(folder, value, payload):
    """Reuse complete original results; never replace a previously published audit."""
    folder.mkdir(parents=True,exist_ok=True)
    artifacts={'games.json.gz':payload, **{name+'.json':json.dumps(content,indent=2,allow_nan=False).encode()+b'\n'
        for name,content in value.items()}}
    for name,content in artifacts.items():
        path=folder/name
        if path.exists():
            if name=='audit.json':
                old=json.loads(path.read_bytes());new=json.loads(content)
                old.pop('audited_at',None);new.pop('audited_at',None)
                if old!=new:raise ValueError('Existing completion audit differs: '+str(path))
            elif name.endswith('.json'):
                if json.loads(path.read_bytes())!=json.loads(content):raise ValueError('Existing completed result differs: '+str(path))
            elif path.read_bytes()!=content:raise ValueError('Existing outcome evidence differs: '+str(path))
        else:path.write_bytes(content)
    if not all((folder/('head-to-head.'+ext)).exists() for ext in ('png','svg')):
        plot(value['result'],folder)
    s=value['result']['summary']; focal=value['result']['focal'];opponent=value['result']['opponent']
    text=f'''# {focal} versus {opponent}

The complete 10,000-game endpoint passed schedules, outcomes, original completed
handoffs, adjudication diagnostics, model/source/engine/parent hashes, both training
audits and the normal final resource-guard exit.

{focal} scored **{s['score']:.2%}** (95% conservative interval
{s['score_ci95'][0]:.2%}–{s['score_ci95'][1]:.2%}): {s['wins']:,} wins,
{s['losses']:,} losses and {s['draws']:,} draws. Draws count as half a win.
There were {s['natural_draws']:,} natural draws and {s['adjudicated_games']:,} adjudications.

![Results](head-to-head.png)

Both trained agents received 50K new games from the same 350K-exposure checkpoint
with exactly matching initial policy/value outputs and inherited optimizer/RNG state.
The attention branch adds a zero-output residual with zero new Adam moments. Both
use Monte Carlo advantages; the parent receives no further training.
Each panel uses 100 games per ordered Hartford matchup, 25 per seat/start stratum,
sampled temperature 1, 20-second games, 50 turns and 6,000 decisions.

One training run per architecture. Pointwise intervals quantify evaluation-game
uncertainty, not training-seed variation or unseen-opponent generalization.
Parent comparisons measure progress against the fixed starting agent only.

Evidence: [audit](audit.json), [result](result.json), [manifest](manifest.json),
[outcomes](games.json.gz), [SVG](head-to-head.svg).
'''
    if not (folder/'README.md').exists():(folder/'README.md').write_text(text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',type=Path,default=BASE/'launch.json')
    parser.add_argument('--output',type=Path,default=BASE)
    args=parser.parse_args();launch=json.loads(args.launch.read_text())
    from evaluate import COMPARISONS,protocol
    args.output.mkdir(parents=True,exist_ok=True)
    results={};audits={};identities=set();seeds=set();redo_evidence=None
    recovery=launch.get('inference_recovery')
    for comparison in COMPARISONS:
        expected=protocol(launch,comparison);panel=launch['evaluations'][comparison]
        command=['env',*[k+'='+v for k,v in launch['environment'].items()],launch['remote']['venv_python'],
            panel['script'],'--launch',launch['remote_launch'],'--comparison',comparison,'--audit-only']
        completed=subprocess.run(launch['remote']['ssh_argv_prefix']+[shlex.join(command)],capture_output=True,timeout=240)
        folder=args.output/comparison;folder.mkdir(parents=True,exist_ok=True)
        log=folder/('finalize-stderr-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.log')
        log.write_bytes(completed.stderr)
        if completed.returncode:raise RuntimeError(completed.stderr.decode())
        value=json.loads(completed.stdout)
        if value['audit']['passed'] is not True or value['audit']['games']!=10000:
            raise ValueError('Incomplete comparison audit')
        payload=base64.b64decode(value.pop('games_gzip_b64'),validate=True)
        if hashlib.sha256(payload).hexdigest()!=value['audit']['games_gzip_sha256']:
            raise ValueError('Fetched outcome checksum mismatch')
        rows=json.loads(gzip.decompress(payload))
        new_ids={r['index'] for r in rows};new_seeds={r['seed'] for r in rows}
        if (len(rows)!=10000 or new_ids!=set(range(expected['game_index_base'],expected['game_index_base']+10000))
                or new_seeds!=set(range(expected['seed'],expected['seed']+10000))
                or identities & new_ids or seeds & new_seeds):
            raise ValueError('Fetched identities/seeds are missing, foreign or overlap another panel')
        identities.update(new_ids);seeds.update(new_seeds)
        if value['manifest']['engine']!=launch['engine'] or value['manifest']['config']!=expected:
            raise ValueError('Fetched endpoint protocol or engine differs')
        if launch.get('attention_redo') is not None:
            redo=value['manifest'].get('attention_redo')
            if (not redo or redo.get('record')!=launch['attention_redo']['record']
                    or redo.get('record_sha256')!=launch['attention_redo']['sha256']
                    or value['audit'].get('attention_redo')!=redo
                    or redo_evidence is not None and redo_evidence!=redo):
                raise ValueError('Endpoint omitted or changed the full attention-redo evidence')
            redo_evidence=redo
        if recovery is not None:
            audit=value['audit']
            if (audit.get('inference_recovery')!=recovery
                    or audit.get('inference_recovery_preservation',{}).get('completed_head_to_head_games')!=10000
                    or (comparison!='head-to-head' and value['manifest'].get('inference_recovery')!=recovery)):
                raise ValueError('Endpoint audit omitted inference recovery provenance')
        save_verified_panel(folder,value,payload)
        results[comparison]=value['result'];audits[comparison]=json.loads((folder/'audit.json').read_text())
    if len(identities)!=30000 or len(seeds)!=30000:raise ValueError('Incomplete final evaluation set')
    evidence=dict(passed=True,games=30000,comparisons=audits,all_ids_and_seeds_disjoint=True,
        both_training_audits_passed=True,guard_exit_code=0,
        limitation='One training run per architecture; pointwise game-level intervals do not establish training-seed variation or unseen-opponent generalization.')
    if redo_evidence is not None:evidence['attention_redo']=redo_evidence
    if recovery is not None:evidence['inference_recovery']=recovery
    for name,value in [('endpoint-completion-audit.json',evidence),('endpoint-results.json',results)]:
        path=args.output/name
        if path.exists():
            if json.loads(path.read_text())!=value:raise ValueError('Existing aggregate results differ')
        else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    if not all((args.output/('comparisons.'+ext)).exists() for ext in ('png','svg')):plot_comparisons(results,args.output)
    print(json.dumps(dict(passed=True,games=30000,comparisons={k:v['summary'] for k,v in results.items()},
        figure=str(args.output/'comparisons.png')),indent=2))


if __name__=='__main__':main()
