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
source=Path(__file__).with_name('snapshot.json')
snapshot=json.loads((source if source.exists() else BASE/'latest-monitor-snapshot.json').read_text())
when=datetime.fromisoformat(snapshot['observed_at']).astimezone(ZoneInfo('America/Phoenix'))
out=source.parent if source.exists() else BASE/'figures'/when.strftime('%Y%m%d-%H%M%S')
out.mkdir(parents=True,exist_ok=True);(out/'snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
r=snapshot['report'];number=max(int(n) for n,e in r['evaluations'].items() if e.get('complete'));e=r['evaluations'][str(number)];a=e['aggregate']
BLUE='#1768ac';TEAL='#087f8c';GRAY='#667085';INK='#17212b';GRID='#e3e8ed';PURPLE='#8754a1'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':16,'axes.titleweight':'bold','axes.edgecolor':'#c4ccd4','axes.labelcolor':INK,'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
def clean(ax):
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color=GRID,lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
def finish(fig,name):
 for suffix in ('png','svg'):fig.savefig(out/f'{name}.{suffix}',dpi=170,bbox_inches='tight',pad_inches=.16)
 plt.close(fig)
# First full evaluation: actual game performance, not training objectives.
keys=sorted(e['opponents'],key=int);cells=[e['opponents'][k] for k in keys]+[a];scores=np.array([c['score']*100 for c in cells]);ci=np.array([c['score_ci95'] for c in cells])*100
fig,ax=plt.subplots(figsize=(8.6,4.9));fig.subplots_adjust(left=.12,right=.96,top=.76,bottom=.24)
fig.suptitle(f'Checkpoint {number} vs its three predecessors',x=.12,y=.98,ha='left')
fig.text(.12,.88,f'{a["games"]:,} sampled games · 100 ordered deck matchups · 40 games per matchup per opponent',fontsize=10,color=GRAY)
ax.axhline(50,color=GRAY,ls='--',lw=1.2)
for i,(y,c) in enumerate(zip(scores,cells)):
 color=TEAL if i==3 else BLUE
 ax.errorbar(i,y,yerr=[[y-ci[i,0]],[ci[i,1]-y]],fmt='o',color=color,ms=9,capsize=6,lw=1.6)
 ax.annotate(f'{y:.2f}%',(i,y),xytext=(0,11),textcoords='offset points',ha='center',fontweight='bold',color=color)
ax.set_xticks(range(4),[f'vs checkpoint {k}' for k in keys]+['Overall']);ax.set_xlim(-.55,3.55);ax.set_ylim(47,55);ax.set_ylabel('Score: wins + half draws');ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));clean(ax)
fig.text(.12,.09,'Error bars: stored 95% Hoeffding bounds. Dashed line: 50% parity.',fontsize=9,color=GRAY)
fig.text(.12,.04,f'{a["wins"]:,} wins · {a["losses"]:,} losses · {a["draws"]:,} adjudicated draws (139 turn limits, 65 timeouts)',fontsize=9,color=GRAY)
finish(fig,'head-to-head-checkpoint-10')
# Critic holdout diagnostic.
rows=r['rounds'];x=np.array([z['round']*1000 for z in rows]);before=np.array([z['validation']['value_before']['mse'] for z in rows]);after=np.array([z['validation']['value_after']['mse'] for z in rows]);ci=np.array([z['validation']['value_mse']['game_bootstrap_95_interval'] for z in rows]);zero=np.array([z['validation']['value_after']['zero_baseline_mse'] for z in rows])
fig,ax=plt.subplots(figsize=(8.6,4.9));fig.subplots_adjust(left=.12,right=.96,top=.76,bottom=.24)
fig.suptitle('Critic accuracy on held-out games',x=.12,y=.98,ha='left')
fig.text(.12,.88,'Terminal reward prediction error · lower is better · 200 fresh whole-game holdouts per round',fontsize=10,color=GRAY)
ax.plot(x,zero,'--',color=GRAY,lw=1.2,label='Predict zero reward');ax.plot(x,before,'o--',color=PURPLE,ms=4,lw=1.3,label='Before update');ax.errorbar(x,after,yerr=[after-ci[:,0],ci[:,1]-after],fmt='o-',color=TEAL,lw=2,ms=5,capsize=4,label='After update (95% interval)')
ax.set_ylim(.25,1.05);ax.set_xlim(650,x.max()+350);ax.set_xticks(x[::2]);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:.0f}k'));ax.set_xlabel('Self-play games collected');ax.set_ylabel('Mean squared error');clean(ax);ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,fontsize=8.5,frameon=False,borderaxespad=0)
fig.text(.12,.09,'Before/after compare the same games within a round; each round uses a different holdout.',fontsize=9,color=GRAY)
fig.text(.12,.04,'Better value prediction alone does not establish stronger play. Intervals bootstrap whole games.',fontsize=9,color=GRAY)
finish(fig,'critic-holdout-error')
# Full matchup matrix.
ids=a['deck_ids'];matrix=np.array(a['score_matrix'])*100
short=['Green','Prowess','Lifegain','Dimir','4C control','Jund','Spells','Artifacts','Discard','Airbend'];long=['Mono-green landfall','Izzet prowess','BW lifegain','Dimir midrange','Four-color control','Jund sacrifice','Izzet spellementals','Jeskai artifacts','Mardu discard','Bant airbending']
fig,ax=plt.subplots(figsize=(8.3,9.2));fig.subplots_adjust(left=.255,right=.91,top=.85,bottom=.28)
fig.suptitle(f'Matchup scores · checkpoint {number}',x=.08,y=.96,ha='left');fig.text(.08,.9,'Against checkpoints 7, 8, 9 · 120 games per cell · wins + half draws',fontsize=10,color=GRAY)
im=ax.imshow(matrix,cmap='RdBu',vmin=0,vmax=100,aspect='equal');ax.set_xticks(range(10),short,rotation=50,ha='right',rotation_mode='anchor',fontsize=10);ax.set_yticks(range(10),long,fontsize=10);ax.set_xlabel('Opponent deck',labelpad=10);ax.set_ylabel('Checkpoint 10’s deck',labelpad=10);ax.tick_params(length=0,pad=8);ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True);ax.grid(which='minor',color='white',lw=1);ax.tick_params(which='minor',bottom=False,left=False)
for i in range(10):
 for j in range(10):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=9.5,color='white' if matrix[i,j]<25 or matrix[i,j]>75 else INK)
cax=fig.add_axes([.93,.33,.022,.47]);cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100]);cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));cb.ax.tick_params(labelsize=9,length=0);cb.outline.set_visible(False)
fig.text(.08,.065,'Rows show the learner deck; columns show the opponent deck. Each cell averages three predecessors.',fontsize=9,color=GRAY);fig.text(.08,.03,'Large differences reflect deck matchups as well as policy behavior, not improvement over random weights.',fontsize=9,color=GRAY)
finish(fig,'matchup-matrix-checkpoint-10')
summary=dict(snapshot_at=snapshot['observed_at'],checkpoint=number,score=a['score'],score_ci95=a['score_ci95'],games=a['games'],opponent_scores={k:e['opponents'][k]['score'] for k in keys},latest_training_round=rows[-1]['round'],latest_critic_mse=after[-1])
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(out);print(json.dumps(summary,indent=2))
