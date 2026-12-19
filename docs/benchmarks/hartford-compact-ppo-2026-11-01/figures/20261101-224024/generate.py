import json,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
BASE=Path('/home/altf4/Code/mtgo-bot/patchwork_automaton/docs/benchmarks/hartford-compact-ppo-2026-11-01')
local=Path(__file__).with_name('snapshot.json')
snapshot=json.loads((local if local.exists() else BASE/'latest-monitor-snapshot.json').read_text())
when=datetime.fromisoformat(snapshot['observed_at']).astimezone(ZoneInfo('America/Phoenix'))
out=local.parent if local.exists() else BASE/'figures'/when.strftime('%Y%m%d-%H%M%S')
out.mkdir(parents=True,exist_ok=True);(out/'snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
pairpath=Path(__file__).with_name('checkpoint10-vs1.json');pair=json.loads((pairpath if pairpath.exists() else BASE/'checkpoint-10-vs-1/raytracer-result.json').read_text());(out/'checkpoint10-vs1.json').write_text(json.dumps(pair,indent=2)+'\n')
r=snapshot['report'];evaluations=sorted((int(n),v) for n,v in r['evaluations'].items() if v.get('complete'));number,e=evaluations[-1];a=e['aggregate'];rows=r['rounds']
BLUE='#1768ac';TEAL='#087f8c';GRAY='#667085';INK='#17212b';GRID='#e3e8ed';PURPLE='#8754a1'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':16,'axes.titleweight':'bold','axes.edgecolor':'#c4ccd4','axes.labelcolor':INK,'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
def clean(ax):
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color=GRID,lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
def finish(fig,name):
 for suffix in ('png','svg'):fig.savefig(out/f'{name}.{suffix}',dpi=170,bbox_inches='tight',pad_inches=.16)
 plt.close(fig)
# Actual comparisons: separate cohorts, not a common-opponent learning curve.
cells=[pair['summary']]+[v['aggregate'] for _,v in evaluations];labels=['10k vs 1k\n4,000 games']+[f'{n}k vs {", ".join(str(q) for q in sorted(v["opponent_rounds"]))}k\n12,000 games' for n,v in evaluations]
scores=np.array([c['score'] for c in cells])*100;bounds=np.array([c['score_ci95'] for c in cells])*100
fig,ax=plt.subplots(figsize=(8.6,4.9));fig.subplots_adjust(left=.12,right=.96,top=.77,bottom=.26)
fig.suptitle('Performance against saved checkpoints',x=.12,y=.98,ha='left')
fig.text(.12,.88,'Sampled play · all 100 ordered matchups · balanced seats and starting players',fontsize=10,color=GRAY)
ax.axhline(50,color=GRAY,ls='--',lw=1.2)
for i,y in enumerate(scores):
 color=TEAL if i==0 else BLUE
 ax.errorbar(i,y,yerr=[[y-bounds[i,0]],[bounds[i,1]-y]],fmt='o',color=color,ms=9,capsize=6,lw=1.7)
 ax.annotate(f'{y:.2f}%',(i,y),xytext=(0,12),textcoords='offset points',ha='center',fontweight='bold',color=color)
ax.set_xticks(range(len(cells)),labels);ax.set_xlim(-.5,len(cells)-.5);ax.set_ylim(47,60);ax.set_ylabel('Score: wins + half draws');ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));clean(ax)
fig.text(.12,.09,'Each point uses the labeled opponents; these are separate comparisons.',fontsize=9,color=GRAY)
fig.text(.12,.04,'Error bars: stored 95% Hoeffding bounds. Dashed line: 50% parity.',fontsize=9,color=GRAY)
finish(fig,'checkpoint-comparisons')
# Critic diagnostics on fresh whole-game holdouts.
x=np.array([z['round']*1000 for z in rows]);before=np.array([z['validation']['value_before']['mse'] for z in rows]);after=np.array([z['validation']['value_after']['mse'] for z in rows]);ci=np.array([z['validation']['value_mse']['game_bootstrap_95_interval'] for z in rows]);zero=np.array([z['validation']['value_after']['zero_baseline_mse'] for z in rows])
fig,ax=plt.subplots(figsize=(8.6,4.9));fig.subplots_adjust(left=.12,right=.96,top=.76,bottom=.24)
fig.suptitle('Critic accuracy on held-out games',x=.12,y=.98,ha='left');fig.text(.12,.88,'Terminal reward prediction error · lower is better · 200 fresh holdout games per update',fontsize=10,color=GRAY)
ax.plot(x,zero,'--',color=GRAY,lw=1.2,label='Predict zero reward');ax.plot(x,before,'o--',color=PURPLE,ms=3,lw=1.2,label='Before update');ax.errorbar(x,after,yerr=[after-ci[:,0],ci[:,1]-after],fmt='o-',color=TEAL,lw=1.8,ms=4,capsize=3,label='After update (95% interval)')
lo=min(ci.min(),before.min())-.06;hi=max(ci.max(),zero.max(),before.max())+.04;ax.set_ylim(lo,hi);ax.set_xlim(400,x.max()+600);ax.set_xticks([1000,5000,10000,15000,20000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:.0f}k'));ax.set_xlabel('Self-play games collected');ax.set_ylabel('Mean squared error');clean(ax);ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,fontsize=8.5,frameon=False,borderaxespad=0)
fig.text(.12,.09,'Before/after compare the same games within a round; each round uses a different holdout.',fontsize=9,color=GRAY);fig.text(.12,.04,'Better value prediction alone does not establish stronger play. Intervals bootstrap whole games.',fontsize=9,color=GRAY)
finish(fig,'critic-holdout-error')
# Latest full matrix.
ids=a['deck_ids'];matrix=np.array(a['score_matrix'])*100
names={'mono-green-landfall':('Green','Mono-green landfall'),'izzet-prowess':('Prowess','Izzet prowess'),'bw-lifegain':('Lifegain','BW lifegain'),'dimir-midrange':('Dimir','Dimir midrange'),'four-color-control':('4C control','Four-color control'),'jund-sacrifice':('Jund','Jund sacrifice'),'izzet-spellementals':('Spells','Izzet spellementals'),'jeskai-artifacts':('Artifacts','Jeskai artifacts'),'mardu-discard':('Discard','Mardu discard'),'bant-airbending':('Airbend','Bant airbending')}
fig,ax=plt.subplots(figsize=(8.3,9.2));fig.subplots_adjust(left=.255,right=.91,top=.85,bottom=.28);fig.suptitle(f'Matchup scores · {number}k checkpoint',x=.08,y=.96,ha='left');fig.text(.08,.9,f'Against checkpoints {", ".join(str(q)+"k" for q in sorted(e["opponent_rounds"]))} · 120 games per cell · wins + half draws',fontsize=10,color=GRAY)
im=ax.imshow(matrix,cmap='RdBu',vmin=0,vmax=100,aspect='equal');ax.set_xticks(range(10),[names[d][0] for d in ids],rotation=50,ha='right',rotation_mode='anchor',fontsize=10);ax.set_yticks(range(10),[names[d][1] for d in ids],fontsize=10);ax.set_xlabel('Opponent deck',labelpad=10);ax.set_ylabel(f'{number}k checkpoint’s deck',labelpad=10);ax.tick_params(length=0,pad=8);ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True);ax.grid(which='minor',color='white',lw=1);ax.tick_params(which='minor',bottom=False,left=False)
for i in range(10):
 for j in range(10):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=9.5,color='white' if matrix[i,j]<25 or matrix[i,j]>75 else INK)
cax=fig.add_axes([.93,.33,.022,.47]);cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100]);cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));cb.ax.tick_params(labelsize=9,length=0);cb.outline.set_visible(False)
fig.text(.08,.065,'Rows show the learner deck; columns show the opponent deck. Each cell averages three predecessors.',fontsize=9,color=GRAY);fig.text(.08,.03,'Large differences reflect deck matchups and policy behavior, not improvement over random weights.',fontsize=9,color=GRAY)
finish(fig,'latest-matchup-matrix')
summary=dict(snapshot_at=snapshot['observed_at'],local_time=when.isoformat(),training_games=r['completed_games'],evaluations={str(n):dict(score=v['aggregate']['score'],ci=v['aggregate']['score_ci95'],games=v['aggregate']['games']) for n,v in evaluations},pair_10k_vs_1k=dict(score=pair['summary']['score'],ci=pair['summary']['score_ci95']),latest_critic_mse=after[-1])
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(out);print(json.dumps(summary,indent=2))
