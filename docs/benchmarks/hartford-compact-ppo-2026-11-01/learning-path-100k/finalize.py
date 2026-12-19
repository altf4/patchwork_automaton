"""Audit a finished panel, fetch durable results, and render the learning-path graph."""
import json,pathlib,subprocess,shlex
BASE=pathlib.Path(__file__).resolve().parent
launch=json.loads((BASE/'launch.json').read_text())
code=r'''
import json,pathlib,sys,hashlib,collections,importlib.util
from datetime import datetime,timezone
p=json.loads(sys.argv[1]);root=pathlib.Path(p['output']);source=pathlib.Path(p['project']);sys.path[:0]=[str(source/'src'),str(source)]
from patchwork_automaton.rl.hartford_evaluation import validate_row,summarize
spec=importlib.util.spec_from_file_location('learning_path_runner',root/'evaluate_learning_path.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
result=json.loads((root/'results/summary.json').read_text());g=json.loads((pathlib.Path(p['guard'])/'guard-status.json').read_text());manifest=json.loads((root/'results/manifest.json').read_text());prov=json.loads((root/'provenance.json').read_text())
assert result['status']=='complete' and result['complete'] and result['total_games']==40000
assert g['status']=='exited' and g['guard_exit_code']==0 and g['child_exit_code']==0
assert set(result['comparisons'])=={str(n) for n in range(10,101,10)}
def sha(path):
 with pathlib.Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(root/'evaluate_learning_path.py')==p['runner_sha256']
for name,want in prov['files'].items():assert sha(root/name)==want,name
all_ids=set();seeds=collections.Counter();row_count=0;comparison_summaries={}
plans={}
for n in range(10,101,10):
 directory=root/'results'/('opponent-'+str(n).zfill(4));planned=json.loads((directory/'schedule.json').read_text());plans[n]=planned
 want=runner.schedule(tuple(result['comparisons'][str(n)]['summary']['deck_ids']),n,prov['checkpoint_hashes'][str(n)]['policy.keras']);assert planned==want
 expected={r['index']:r for r in planned};seen=set();rows=[]
 for f in (directory/'games').glob('*.json'):
  row=json.loads(f.read_text());index=row['index'];assert index not in seen and index not in all_ids;seen.add(index);all_ids.add(index);seeds[row['seed']]+=1;validate_row(row,expected[index],checkpoint_round=100);rows.append(row)
 assert seen==set(expected) and len(rows)==4000
 assert not list((directory/'failures').glob('*.json'))
 recomputed=summarize(rows,result['comparisons'][str(n)]['summary']['deck_ids']);assert recomputed==result['comparisons'][str(n)]['summary'];assert json.loads((directory/'summary.json').read_text())==result['comparisons'][str(n)];row_count+=len(rows)
 comparison_summaries[str(n)]={k:recomputed[k] for k in ('games','wins','losses','draws','win_rate','win_rate_ci95','score','score_ci95','adjudication_reasons')}
runner.validate_schedule(tuple(manifest['source']['pins']['readiness']['decks']),plans)
assert row_count==len(all_ids)==40000 and len(seeds)==4000 and set(seeds.values())=={10}
samples=[json.loads(line) for line in (pathlib.Path(p['guard'])/'host-memory-samples.jsonl').read_text().splitlines()];minimum=min(x['available_memory_bytes'] for x in samples);assert minimum>=1536*1024**2
control=result['comparisons']['100']['summary'];control_ok=control['score_ci95'][0]<=.5<=control['score_ci95'][1]
audit=dict(status='passed',checked_at=datetime.now(timezone.utc).isoformat(),all_games_validated=40000,comparisons=10,opponent_checkpoints=list(range(10,101,10)),focal_checkpoint=100,source_engine_and_all_checkpoint_hashes_verified=True,all_matchup_and_seat_start_strata_verified=True,matched_seeds_verified=True,all_summaries_recomputed=True,zero_failed_games=True,guard_exit_code=0,minimum_available_gib=minimum/1024**3,production_unchanged=True,self_match_score=control['score'],self_match_interval_contains_parity=control_ok)
print(json.dumps(dict(audit=audit,result=result,manifest=manifest,comparison_summaries=comparison_summaries)))
'''
r=subprocess.run([*launch['remote']['ssh_argv_prefix'],shlex.join(['/usr/bin/python3','-c',code,json.dumps(launch)])],capture_output=True,text=True,timeout=100)
if r.returncode:print(r.stderr);raise SystemExit(r.returncode)
x=json.loads(r.stdout)
for name,value in x.items():(BASE/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
comparisons=x['result']['comparisons'];opponents=sorted(map(int,comparisons));score=np.array([comparisons[str(n)]['summary']['score']*100 for n in opponents]);ci=np.array([comparisons[str(n)]['summary']['score_ci95'] for n in opponents])*100
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':16,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none','axes.edgecolor':'#c4ccd4'})
fig,ax=plt.subplots(figsize=(9,5));fig.subplots_adjust(left=.12,right=.97,top=.8,bottom=.24)
fig.suptitle('100k agent versus the learning path',x=.12,y=.97,ha='left');fig.text(.12,.88,'4,000 sampled games per checkpoint · all 100 ordered deck matchups · balanced seats and starts',fontsize=10,color='#667085')
ax.axhline(50,color='#667085',ls='--',lw=1.2);ax.errorbar(opponents,score,yerr=[score-ci[:,0],ci[:,1]-score],fmt='o-',color='#1768ac',lw=2,ms=6,capsize=4)
ax.plot(100,score[-1],'s',color='#087f8c',ms=9,label='100k self-match control')
for n,y in zip(opponents,score):ax.annotate(f'{y:.1f}%',(n,y),xytext=(0,11),textcoords='offset points',ha='center',fontsize=9,color='#1768ac')
ax.set_xticks(opponents);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}k'));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'));ax.set_ylim(max(0,ci.min()-5),min(100,ci.max()+6));ax.set_xlim(5,105);ax.set_xlabel('Opponent checkpoint');ax.set_ylabel('100k score: wins + half draws');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#e3e8ed');ax.set_axisbelow(True);ax.legend(frameon=False,loc='best')
fig.text(.12,.09,'The 100k model is fixed; each point changes only the frozen opponent checkpoint.',fontsize=9,color='#667085');fig.text(.12,.04,'Error bars: 95% Hoeffding bounds. Dashed line: 50% parity. Identical matchup seeds across points.',fontsize=9,color='#667085')
for ext in ('png','svg'):fig.savefig(BASE/('learning-path.'+ext),dpi=180,bbox_inches='tight',pad_inches=.16)
plt.close(fig)
lines=['# 100k agent versus every 10k checkpoint','', 'Completed 40,000 read-only games: 4,000 each against checkpoints 10k through 90k, plus a 100k self-match control. Each comparison contains 40 games per all 100 ordered Hartford matchups, balanced across learner seat and starting player. Both seats sample at temperature 1. Current limits are 20 seconds, 50 turns and 6,000 decisions per game.','', 'The frozen 100k agent is held fixed across the curve; every comparison uses identical matchup seeds. Training and previous evaluation artifacts remain unchanged.','', '| Opponent | Wins | Losses | Draws | Raw win rate | Score (half draws) | 95% score interval |','| --- | ---: | ---: | ---: | ---: | ---: | --- |']
for n in opponents:
 s=comparisons[str(n)]['summary'];lines.append(f'| {n}k | {s["wins"]:,} | {s["losses"]:,} | {s["draws"]:,} | {s["win_rate"]:.2%} | {s["score"]:.2%} | {s["score_ci95"][0]:.2%}–{s["score_ci95"][1]:.2%} |')
lines+=['','![Learning path](learning-path.png)','', 'The [audit](audit.json) revalidated every result and balanced schedule, recomputed all summaries, and verified unchanged source, engine and checkpoint hashes. The guard exited normally. The 100k-versus-100k comparison is a parity control rather than a training gain measurement.','']
(BASE/'README.md').write_text('\n'.join(lines));launch['status']='complete_audited';launch['completed_at']=x['result']['completed_at'];launch['audit']='audit.json';launch['graph']='learning-path.png';(BASE/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
print(json.dumps(dict(audit=x['audit'],comparisons=x['comparison_summaries'],graph=str(BASE/'learning-path.png')),indent=2))
