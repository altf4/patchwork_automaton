import json,pathlib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
P=pathlib.Path('patchwork_automaton/docs/benchmarks/standard-ppo-100000-compact-2026-10-28/selfplay-250k'); d=json.loads((P/'results.json').read_text())
names=['mono-green-landfall','izzet-prowess','bw-lifegain']; short=['MG','IZ','BW']
def matrix(ax,key,mode,title):
 cells=d[key][mode]['cells']; arr=[]
 for a in names:
  arr.append([100*cells[f'{a}-vs-{b}-{mode}']['wins']/cells[f'{a}-vs-{b}-{mode}']['games'] for b in names])
 ax.imshow(arr,cmap='RdYlBu',norm=Normalize(vmin=35,vmax=70)); ax.set_xticks(range(3),short); ax.xaxis.tick_top(); ax.set_yticks(range(3),short); ax.set_title(title,fontsize=13,pad=22,fontweight='bold')
 for i in range(3):
  for j in range(3): ax.text(j,i,f'{arr[i][j]:.1f}%',ha='center',va='center',fontsize=14,fontweight='bold',color=('white' if arr[i][j] >= 68 else 'black'))
 ax.tick_params(length=0); ax.set_xlabel('Opponent deck',fontsize=10); ax.set_ylabel('Agent deck',fontsize=10)
with PdfPages('/tmp/selfplay-pdf/new-pages.pdf') as pdf:
 fig=plt.figure(figsize=(14.03,20.96)); fig.suptitle('250k controlled experiment: sampled matchup win rates',fontsize=23,fontweight='bold',y=.965)
 fig.text(.5,.938,'Rows: agent deck   |   Columns: opponent deck   |   400 games per cell',ha='center',fontsize=14)
 fig.text(.5,.922,'MG = Mono-Green Landfall   |   IZ = Izzet Prowess   |   BW = BW Lifegain',ha='center',fontsize=12)
 gs=fig.add_gridspec(3,6,left=.075,right=.925,top=.87,bottom=.20,hspace=.55,wspace=.60)
 for i,(key,title) in enumerate([('tactical-cp200','200k parent vs tactical'),('tactical-control250','250k scripted control vs tactical'),('tactical-treatment250','250k self-play vs tactical')]): matrix(fig.add_subplot(gs[0,i*2:i*2+2]),key,'sampled',title)
 for i,(key,title) in enumerate([('aggro-control250','250k scripted control vs StandardAggro'),('aggro-treatment250','250k self-play vs StandardAggro')]): matrix(fig.add_subplot(gs[1,1+i*2:3+i*2]),key,'sampled',title)
 ax=fig.add_subplot(gs[2,:]); ax.axis('off'); ax.text(.03,.94,'Controlled comparison',fontsize=18,fontweight='bold',va='top')
 ax.text(.03,.77,'Tactical baseline: self-play 53.89% vs control 54.36%  |  difference -0.47 percentage points',fontsize=14,va='top')
 ax.text(.03,.65,'Matched-seed 95% interval: -1.90 to +0.95 points (400 seed clusters, 3,600 pairs).',fontsize=13,va='top')
 ax.text(.03,.48,'StandardAggro: self-play 61.86% vs control 62.97%  |  difference -1.11 points',fontsize=14,va='top')
 ax.text(.03,.36,'Matched-seed 95% interval: -2.35 to +0.13 points. Draws count as non-wins.',fontsize=13,va='top')
 ax.text(.03,.17,'The tactical and StandardAggro opponents differ; do not join these results as one time series.',fontsize=12,va='top')
 fig.text(.075,.11,'Both 250k branches start from the same 200k checkpoint and add 50k games. Tactical and StandardAggro\nuse separate fixed opponents. Two failed greedy tactical games were excluded with user approval;\nthe sampled comparison shown here is complete. See the accompanying report for limitations.',fontsize=12,linespacing=1.5)
 pdf.savefig(fig); plt.close(fig)
 fig=plt.figure(figsize=(14.03,20.96)); fig.suptitle('Direct head-to-head: self-play 250k vs 200k parent',fontsize=23,fontweight='bold',y=.965)
 fig.text(.5,.937,'Both agents use the same mode  |  400 games per matchup and mode  |  balanced seat and start',ha='center',fontsize=14)
 gs=fig.add_gridspec(3,4,left=.10,right=.90,top=.87,bottom=.21,hspace=.55,wspace=.60)
 matrix(fig.add_subplot(gs[0,0:2]),'head-to-head','sampled','Sampled vs sampled')
 matrix(fig.add_subplot(gs[0,2:4]),'head-to-head','greedy','Greedy vs greedy')
 ax=fig.add_subplot(gs[1,:]); ax.axis('off'); ax.text(.03,.97,'Overall results',fontsize=18,fontweight='bold',va='top')
 ax.text(.03,.79,'Sampled: 1,863 wins / 1,736 losses / 1 timeout draw   |   51.75% wins',fontsize=15,va='top')
 ax.text(.03,.66,'Greedy:    1,845 wins / 1,754 losses / 1 timeout draw   |   51.25% wins',fontsize=15,va='top')
 ax.text(.03,.50,'Approximate 95% win-rate intervals: sampled 50.1-53.4%; greedy 49.6-52.9%.',fontsize=13,va='top')
 ax.text(.03,.35,'Win rates count draws as non-wins. Two draws were 60-second timeout adjudications.',fontsize=13,va='top')
 ax.text(.03,.20,'This direct matchup compares 250k self-play with its own 200k parent; it does not',fontsize=13,va='top'); ax.text(.03,.12,'isolate the effect of self-play from the additional 50k training games.',fontsize=13,va='top')
 ax=fig.add_subplot(gs[2,:]); ax.axis('off'); ax.text(.03,.90,'Reading these pages',fontsize=17,fontweight='bold',va='top')
 ax.text(.03,.74,'MG = Mono-Green Landfall   |   IZ = Izzet Prowess   |   BW = BW Lifegain',fontsize=13,va='top')
 ax.text(.03,.59,'Rows are the 250k agent deck; columns are its 200k opponent deck.',fontsize=13,va='top')
 ax.text(.03,.44,'The prior four pages reproduce the original 200k training report unchanged.',fontsize=13,va='top')
 fig.text(.10,.12,'Audit: 7,200 full-game records; exact seeds, roles and checkpoint pins verified.\nPilot games are excluded. Greedy outcomes can vary across independent parallel runs.',fontsize=12,linespacing=1.5)
 pdf.savefig(fig);plt.close(fig)
