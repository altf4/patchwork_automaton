"""Audit both completed panels and draw standalone comparison figures."""
import json,pathlib,subprocess,shlex
BASE=pathlib.Path(__file__).resolve().parent
p=json.loads((BASE/'launch.json').read_text())
code=r'''import json,pathlib,sys,hashlib,collections,importlib.util,os
from datetime import datetime,timezone
p=json.loads(sys.argv[1]);r=pathlib.Path(p['output']);source=pathlib.Path(p['project']);sys.path[:0]=[str(source/'src'),str(source)]
from patchwork_automaton.rl.hartford_evaluation import validate_row,summarize,outcome_summary
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS,STANDARD_DECKS
result=json.loads((r/'summary.json').read_text());g=json.loads((pathlib.Path(p['guard'])/'guard-status.json').read_text());prov=json.loads((r/'provenance.json').read_text())
assert result['status']=='complete' and result['games']==7600 and result['all_training_source_engine_checkpoint_hashes_unchanged']
assert g['status']=='exited' and g['guard_exit_code']==g['child_exit_code']==0 and g['windows_awake']['release']['graceful_release']
try:os.kill(g['child_pid'],0)
except ProcessLookupError:pass
else:raise RuntimeError('Evaluation child remains alive')
def sha(path):
 with pathlib.Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(r/'provenance.json')==p['provenance_sha256']
for name,want in prov['files'].items():assert sha(r/name)==want,name
for name,want in p['script_hashes'].items():assert sha(r/name)==want,name
panels={};audits={};manifests={}
for label,total,cells,repeats in (('pair',4000,100,40),('baseline',3600,9,400)):
 folder=r/label;root=folder/'results';saved=json.loads((root/'summary.json').read_text());assert saved==result[label] and saved['status']=='complete' and saved['training'] is False
 manifest=json.loads((root/'manifest.json').read_text());assert manifest['checkpoint_round']==200 and manifest['games']==total and manifest['game_timeout']==(20 if label=='pair' else 60) and manifest['max_turns']==50 and manifest['max_decisions']==6000 and manifest['policy']=='sampled temperature 1'
 assert sha(root/'schedule.json')==manifest['schedule_sha256'];provenance=json.loads((folder/'provenance.json').read_text());assert manifest['source']==provenance
 for name,want in provenance['files'].items():assert sha(folder/name)==want,name
 planned=json.loads((root/'schedule.json').read_text());expected={z['index']:z for z in planned};assert len(expected)==len(planned)==total
 rows=[];seen=set()
 for f in (root/'games').glob('*.json'):
  row=json.loads(f.read_text());assert row['index'] not in seen;seen.add(row['index']);validate_row(row,expected[row['index']],checkpoint_round=200);rows.append(row)
 assert seen==set(expected) and len(rows)==total and not list((root/'failures').glob('*.json'))
 strata=collections.Counter((z['learner_deck'],z['opponent_deck'],z['learner_seat'],z['starting_player']) for z in rows);assert len(strata)==cells*4 and set(strata.values())=={repeats//4}
 if label=='pair':
  assert manifest['opponent_round']==100 and set(manifest['checkpoint_hashes'])=={'100','200'}
  assert manifest['checkpoint_hashes']=={n:prov['checkpoint_hashes'][n]['policy.keras'] for n in ('100','200')}
  decks=tuple(HARTFORD_DECKS)
  for row in planned:
   index=row['index'];cell,repeat=divmod(index,40);assert row['seed']==2126110200000+index and row['learner_deck']==decks[cell//10] and row['opponent_deck']==decks[cell%10] and row['learner_seat']==repeat%2 and row['starting_player']==f'P{(repeat//2)%2}' and row['opponent_version']==100
  assert len({z['seed'] for z in rows})==4000
  assert summarize(rows,decks)==saved['summary'];aggregate=saved['summary']
 else:
  assert manifest['checkpoint_sha256']==prov['checkpoint_hashes']['200']['policy.keras'];decks=tuple(STANDARD_DECKS);assert len(decks)==3
  for row in planned:
   cell,repeat=divmod(row['index'],400);assert row['seed']==802610300000+repeat and row['learner_deck']==decks[cell//3] and row['opponent_deck']==decks[cell%3] and row['learner_seat']==repeat%2 and row['starting_player']==f'P{(repeat//2)%2}'
  seeds=collections.Counter(z['seed'] for z in rows);assert len(seeds)==400 and set(seeds.values())=={9}
  spec=importlib.util.spec_from_file_location('scripted_runner',folder/'evaluate_baselines.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
  def summary(group,clustered=False):
   z=outcome_summary(group)
   if clustered:z.update(runner.cluster_intervals(group))
   return z
  # Match persistence order so deterministic cluster accumulation matches exactly.
  # Individual seed groups have integer counts and are independent of file order.
  assert summary(rows,True)==saved['aggregate']
  for deck in decks:
   assert summary([z for z in rows if z['opponent_deck']==deck],True)==saved['by_opponent'][deck]
   assert summary([z for z in rows if z['learner_deck']==deck],True)==saved['by_learner'][deck]
   for other in decks:assert summary([z for z in rows if z['learner_deck']==deck and z['opponent_deck']==other])==saved['matchups'][deck][other]
  for name,want in provenance['original_baseline_hashes'].items():assert sha(source/name)==want,name
  aggregate=saved['aggregate']
 panels[label]=saved;manifests[label]=manifest;audits[label]=dict(status='passed',games=total,ordered_matchups=cells,games_per_matchup=repeats,balanced_seats_and_starts=True,complete_schedules_verified=True,summaries_recomputed=True,zero_failed_games=True,source_engine_checkpoint_and_runner_hashes_unchanged=True)
samples=[json.loads(line) for line in (pathlib.Path(p['guard'])/'host-memory-samples.jsonl').read_text().splitlines()];minimum=min(z['available_memory_bytes'] for z in samples);assert minimum>=1536*1024**2 and max(z['low_memory_seconds'] for z in samples)==0
training=json.loads((pathlib.Path(p['production_output'])/'report.json').read_text());assert training['status']=='complete' and training['completed_games']==200000 and training['evaluation_games']==156000
print(json.dumps(dict(audit=dict(status='passed',checked_at=datetime.now(timezone.utc).isoformat(),games=7600,panels=audits,guard_exit_code=0,minimum_available_gib=minimum/1024**3,production_remains_complete_and_unchanged=True,all_201_training_checkpoints_unchanged=True),result=panels,manifests=manifests)))'''
r=subprocess.run([*p['remote']['ssh_argv_prefix'],shlex.join(['/usr/bin/env','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1',p['remote']['venv_python'],'-c',code,json.dumps(p)])],capture_output=True,text=True,timeout=100)
(BASE/'finalize.log').write_text(r.stderr)
if r.returncode:print(r.stdout,r.stderr);raise SystemExit(r.returncode)
x=json.loads(r.stdout)
for name,value in x.items():(BASE/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none','axes.edgecolor':'#b8c2cc'})
labels={'mono-green-landfall':'Mono-green landfall','izzet-prowess':'Izzet prowess','bw-lifegain':'BW lifegain','dimir-midrange':'Dimir midrange','four-color-control':'Four-color control','jund-sacrifice':'Jund sacrifice','izzet-spellementals':'Izzet spellementals','jeskai-artifacts':'Jeskai artifacts','mardu-discard':'Mardu discard','bant-airbending':'Bant airbending'}

def draw(name,title,subtitle,bar_labels,summaries,decks,matrix,footnote):
 fig=plt.figure(figsize=(13.2,8.0));grid=fig.add_gridspec(1,2,width_ratios=[1,1.7],wspace=.44,left=.16,right=.94,top=.79,bottom=.31);ax=fig.add_subplot(grid[0]);heat=fig.add_subplot(grid[1]);fig.suptitle(title,x=.06,y=.97,ha='left',fontsize=19,fontweight='bold');fig.text(.06,.9,subtitle,fontsize=11,color='#52606d')
 values=np.array([s['score']*100 for s in summaries]);ci=np.array([s['score_ci95'] for s in summaries])*100;positions=np.arange(len(values));ax.barh(positions,values,color=['#1768ac']+['#55a5c8']*(len(values)-1),height=.55);ax.errorbar(values,positions,xerr=[values-ci[:,0],ci[:,1]-values],fmt='none',ecolor='#243b53',capsize=4,lw=1.4);ax.axvline(50,ls='--',color='#7b8794',lw=1.2);ax.set_yticks(positions,bar_labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.xaxis.set_major_formatter(PercentFormatter(100));ax.set_xlabel('200k score (wins + half draws)');ax.set_title('Aggregate scores',pad=14);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',color='#e5e9ef',alpha=.7);ax.set_axisbelow(True)
 for y,v in zip(positions,values):ax.text(min(v+4,92),y,f'{v:.1f}%',va='center',fontweight='bold',color='#243b53')
 image=heat.imshow(np.array(matrix)*100,vmin=0,vmax=100,cmap='RdBu',aspect='equal');n=len(decks);heat.set_xticks(range(n),[labels[d] for d in decks],rotation=48,ha='right',fontsize=8 if n==10 else 10);heat.set_yticks(range(n),[labels[d] for d in decks],fontsize=8 if n==10 else 10);heat.set_xlabel('Opponent deck');heat.set_ylabel('200k agent deck');heat.set_title('Score by ordered deck matchup',pad=14)
 for i in range(n):
  for j in range(n):
   value=matrix[i][j]*100;heat.text(j,i,f'{value:.0f}%',ha='center',va='center',color='white' if value<25 or value>75 else '#172b4d',fontsize=7 if n==10 else 12)
 cb=fig.colorbar(image,ax=heat,fraction=.045,pad=.03);cb.ax.yaxis.set_major_formatter(PercentFormatter(100));cb.set_label('200k score');fig.text(.06,.055,footnote,fontsize=10,color='#52606d');fig.text(.06,.018,'Sampled play at temperature 1 · balanced learner seats and starting players · no training during evaluation',fontsize=10,color='#52606d')
 for ext in ('png','svg'):fig.savefig(BASE/(name+'.'+ext),dpi=180,bbox_inches='tight',pad_inches=.18)
 plt.close(fig)
pair=x['result']['pair']['summary'];baseline=x['result']['baseline'];decks=pair['deck_ids']
draw('200k-vs-100k','200k agent versus 100k agent','4,000 games · 100 ordered Hartford matchups · 40 games per matchup',['Overall','On the play','On the draw'],[pair,pair['on_play'],pair['on_draw']],decks,pair['score_matrix'],'Error bars: 95% Hoeffding bounds. Dashed line: 50% parity. Individual cells have only 40 games.')
decks=x['manifests']['baseline']['decks'];matrix=[[baseline['matchups'][a][b]['score'] for b in decks] for a in decks]
draw('200k-vs-scripted','200k agent versus scripted baselines','Original three-deck StandardAggro benchmark · 3,600 games · 400 games per matchup',['Overall']+['vs '+labels[d] for d in decks],[baseline['aggregate']]+[baseline['by_opponent'][d] for d in decks],decks,matrix,'Error bars: 95% bootstrap intervals clustered by the 400 repeated seed offsets. Dashed line: 50% parity.')
lines=['# Post-200k comparisons','', 'Both separately recorded evaluation panels completed and passed their audits. Training, all 201 checkpoints and earlier studies remain unchanged. Both seats in the neural comparison sample at temperature 1; the baseline opponent uses the original StandardAggro script with the original three decklists.','', '| Comparison | Games | Wins | Losses | Draws | Raw win rate | Score (half draws) | 95% score interval |','|---|---:|---:|---:|---:|---:|---:|---|']
for name,s in [('200k vs 100k',pair),('200k vs scripted (overall)',baseline['aggregate'])]+[('200k vs scripted '+labels[d],baseline['by_opponent'][d]) for d in decks]:lines.append(f'| {name} | {s["games"]:,} | {s["wins"]:,} | {s["losses"]:,} | {s["draws"]:,} | {s["win_rate"]:.2%} | {s["score"]:.2%} | {s["score_ci95"][0]:.2%}–{s["score_ci95"][1]:.2%} |')
lines+=['','![200k versus 100k](200k-vs-100k.png)','','![200k versus scripted](200k-vs-scripted.png)','','The Hartford panel uses the production limits: 20 seconds, 50 turns and 6,000 decisions. The original scripted benchmark retains its 60-second deadline, 50 turns, 6,000 decisions, 400 seeds repeated across nine cells and 400 games per cell. Timeout/turn-limit draws are retained with diagnostics. Baseline aggregate and opponent intervals cluster the repeated seeds. The same frozen current engine is used throughout these two new panels; historical 100k studies used an earlier engine, so their scores are not included as a controlled before/after baseline comparison.','', 'See [audit.json](audit.json), [result.json](result.json), [manifests.json](manifests.json) and [launch.json](launch.json).','']
(BASE/'README.md').write_text('\n'.join(lines));p.update(status='complete_audited',audit='audit.json',figures=['200k-vs-100k.png','200k-vs-scripted.png'],completed_at=x['audit']['checked_at']);(BASE/'launch.json').write_text(json.dumps(p,indent=2)+'\n')
print(json.dumps(dict(audit=x['audit'],pair={k:pair[k] for k in ('games','wins','losses','draws','win_rate','score','score_ci95','adjudication_reasons')},baseline={k:baseline['aggregate'][k] for k in ('games','wins','losses','draws','win_rate','score','score_ci95','adjudication_reasons')},baseline_by_opponent={d:{k:baseline['by_opponent'][d][k] for k in ('score','win_rate','score_ci95')} for d in decks}),indent=2))
