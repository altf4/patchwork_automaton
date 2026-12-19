import json, shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

BASE=Path('/home/altf4/Code/mtgo-bot/patchwork_automaton/docs/benchmarks/hartford-ppo-100000-2026-11-01')
snapshot=json.loads(Path(__file__).with_name('snapshot.json').read_text())
when=datetime.fromisoformat(snapshot['observed_at']).astimezone(ZoneInfo('America/Phoenix'))
out=Path(__file__).resolve().parent
(out/'snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
report=snapshot['report']; evaluations=sorted(((int(k),v) for k,v in report['evaluations'].items() if v.get('complete')),key=lambda p:p[0])
rounds=report['rounds'];latest,ev=evaluations[-1]
BLUE='#1768ac';TEAL='#087f8c';GRAY='#667085';INK='#17212b';GRID='#e3e8ed';PURPLE='#8754a1'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':16,'axes.titleweight':'bold','axes.labelsize':12,'axes.edgecolor':'#c4ccd4','axes.labelcolor':INK,'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
stamp=when.strftime('%b %-d, %Y · %-I:%M %p MST')

def clean(ax):
 ax.spines[['top','right']].set_visible(False)
 ax.grid(axis='y',color=GRID,linewidth=.8);ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=7)

def finish(fig,name):
 fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.16)
 fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.16)
 plt.close(fig)

# 1. The requested rolling head-to-head metric, using only complete evaluations.
x=np.array([k*1000 for k,_ in evaluations]);y=np.array([v['aggregate']['score']*100 for _,v in evaluations]);ci=np.array([v['aggregate']['score_ci95'] for _,v in evaluations])*100
fig,ax=plt.subplots(figsize=(8.3,4.8));fig.subplots_adjust(left=.12,right=.97,top=.79,bottom=.25)
fig.suptitle('Head-to-head performance vs recent checkpoints',x=.12,y=.97,ha='left')
fig.text(.12,.875,f'{len(evaluations)} evaluated checkpoints · {sum(v["aggregate"]["games"] for _,v in evaluations):,} evaluation games · {stamp}',fontsize=10,color=GRAY)
ax.axhline(50,color=GRAY,ls=(0,(4,3)),lw=1.1,label='50% parity')
ax.errorbar(x,y,yerr=np.array([y-ci[:,0],ci[:,1]-y]),fmt='o-',color=BLUE,lw=2.2,ms=7,capsize=5,elinewidth=1.5,label='Score with 95% interval')
for a,b in list(zip(x,y))[::3] + [(x[-1],y[-1])]:ax.annotate(f'{b:.2f}%',(a,b),xytext=(0,12),textcoords='offset points',ha='center',fontsize=11,fontweight='bold',color=BLUE,bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
lo,hi=min(ci.min(),50),max(ci.max(),50);pad=(hi-lo)*.17
ax.set_ylim(lo-pad,hi+pad);ax.set_xlim(x.min()-300,x.max()+300);ax.set_xticks(x);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:,.0f}'));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'))
ax.set_xlabel('Self-play games collected');ax.set_ylabel('Wins + half of draws (%)');clean(ax)
handles,labels=ax.get_legend_handles_labels();ax.legend(handles[::-1],labels[::-1],loc='lower right',frameon=False,fontsize=9)
fig.text(.12,.075,'Each point faces up to three predecessors; opponents change as training advances.',fontsize=9,color=GRAY)
fig.text(.12,.035,'Intervals are stored 95% Hoeffding bounds. The action cap changed during checkpoint 2 evaluation.',fontsize=8.7,color=GRAY)
finish(fig,'head-to-head-trend')

# 2. Paired same-holdout before/after critic diagnostics, not a game win metric.
x=np.array([r['round']*1000 for r in rounds]);before=np.array([r['validation']['value_before']['mse'] for r in rounds]);after=np.array([r['validation']['value_mse']['mean'] for r in rounds]);ci=np.array([r['validation']['value_mse']['game_bootstrap_95_interval'] for r in rounds]);zero=np.array([r['validation']['value_after']['zero_baseline_mse'] for r in rounds])
fig,ax=plt.subplots(figsize=(8.3,4.8));fig.subplots_adjust(left=.12,right=.97,top=.79,bottom=.25)
fig.suptitle('Critic accuracy on held-out games',x=.12,y=.97,ha='left')
fig.text(.12,.875,'Terminal-reward prediction error · lower is better · 200 new holdout games per checkpoint',fontsize=10,color=GRAY)
ax.plot(x,zero,color=GRAY,lw=1.2,ls=(0,(3,3)),label='Predict zero reward')
ax.plot(x,before,'o--',color=PURPLE,ms=5,lw=1.5,label='Before update')
ax.errorbar(x,after,yerr=np.array([after-ci[:,0],ci[:,1]-after]),fmt='o-',color=TEAL,ms=7,lw=2.2,capsize=5,elinewidth=1.2,label='After update (95% interval)')
for index,(a,b) in enumerate(zip(x,after)):
 if index not in (0, len(x)-1): continue
 ax.annotate(f'{b:.3f}',(a,b),xytext=(10,9 if index in (1,3) else -18),textcoords='offset points',ha='left',fontsize=10,fontweight='bold',color=TEAL,bbox=dict(facecolor='white',edgecolor='none',pad=1))
lo=min(ci.min(),before.min(),zero.min());hi=max(ci.max(),before.max(),zero.max());ax.set_ylim(lo-(hi-lo)*.18,hi+(hi-lo)*.1)
ax.set_xlim(x.min()-300,x.max()+300);ax.set_xticks(x);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:,.0f}'));ax.set_xlabel('Self-play games collected');ax.set_ylabel('Mean squared error');clean(ax)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=8.5,columnspacing=1.2,handlelength=1.8,borderaxespad=0)
fig.text(.12,.075,'Before/after use the same held-out games within each round; rounds use different games.',fontsize=9,color=GRAY)
fig.text(.12,.035,'Error bars bootstrap whole games. Better value prediction does not by itself establish stronger play.',fontsize=9,color=GRAY)
finish(fig,'critic-holdout-error')

# 3. Latest complete 10 × 10 matrix, equally averaged over historical opponents.
ids=ev['aggregate']['deck_ids'];matrix=np.asarray(ev['aggregate']['score_matrix'])*100
short={'mono-green-landfall':'Green','izzet-prowess':'Prowess','bw-lifegain':'Lifegain','dimir-midrange':'Dimir','four-color-control':'4C control','jund-sacrifice':'Jund','izzet-spellementals':'Spells','jeskai-artifacts':'Artifacts','mardu-discard':'Discard','bant-airbending':'Airbend'}
long={'mono-green-landfall':'Mono-green landfall','izzet-prowess':'Izzet prowess','bw-lifegain':'BW lifegain','dimir-midrange':'Dimir midrange','four-color-control':'Four-color control','jund-sacrifice':'Jund sacrifice','izzet-spellementals':'Izzet spellementals','jeskai-artifacts':'Jeskai artifacts','mardu-discard':'Mardu discard','bant-airbending':'Bant airbending'}
fig,ax=plt.subplots(figsize=(8.3,9.2));fig.subplots_adjust(left=.255,right=.91,top=.85,bottom=.28)
fig.suptitle(f'Matchup scores · checkpoint {latest}',x=.08,y=.96,ha='left')
fig.text(.08,.9,f'Against checkpoints {", ".join(map(str,sorted(ev["opponent_rounds"]))) } · {40*len(ev["opponent_rounds"])} games per cell · wins + half draws',fontsize=10,color=GRAY)
im=ax.imshow(matrix,cmap='RdBu',vmin=0,vmax=100,aspect='equal')
ax.set_xticks(range(10),[short[d] for d in ids],rotation=50,ha='right',rotation_mode='anchor',fontsize=10)
ax.set_yticks(range(10),[long[d] for d in ids],fontsize=10)
ax.set_xlabel('Opponent deck',labelpad=10);ax.set_ylabel('Current model’s deck',labelpad=10)
ax.tick_params(length=0,pad=8);ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True);ax.grid(which='minor',color='white',linewidth=1.0);ax.tick_params(which='minor',bottom=False,left=False)
for i in range(10):
 for j in range(10):
  color='white' if matrix[i,j]<25 or matrix[i,j]>75 else INK
  ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=9.5,color=color)
cax=fig.add_axes([.93,.33,.022,.47]);cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100]);cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));cb.ax.tick_params(labelsize=9,length=0);cb.outline.set_visible(False)
fig.text(.08,.065,'Rows show the learner deck; columns show the opponent deck. Each cell averages three checkpoints.',fontsize=9,color=GRAY)
fig.text(.08,.03,'This includes deck-strength differences; it is not an improvement-over-initial-model matrix.',fontsize=9,color=GRAY)
finish(fig,'latest-matchup-matrix')

summary=dict(snapshot_at=snapshot['observed_at'],local_time=stamp,completed_evaluations=len(evaluations),latest_evaluated_checkpoint=latest,evaluation_games=sum(v['aggregate']['games'] for _,v in evaluations),latest_score=ev['aggregate']['score'],latest_score_ci95=ev['aggregate']['score_ci95'],active_progress=snapshot['progress'],figures=['head-to-head-trend.png','critic-holdout-error.png','latest-matchup-matrix.png'])
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(str(out));print(json.dumps(summary,indent=2))
