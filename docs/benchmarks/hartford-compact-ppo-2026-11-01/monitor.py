"""Read-only raytracer audit; persist local monitor observations, never restart."""
import json,pathlib,shlex,subprocess
from datetime import datetime,timezone
BASE=pathlib.Path('/home/altf4/Code/mtgo-bot/patchwork_automaton/docs/benchmarks/hartford-compact-ppo-2026-11-01')
p=BASE/'launch.json';d=json.loads(p.read_text())
code=r'''
import json,pathlib,hashlib,math,os,sys,shutil,subprocess
from datetime import datetime,timezone
p=json.loads(sys.argv[1]);r=pathlib.Path(p['production']['output']);gp=pathlib.Path(p['production']['guard']);project=pathlib.Path(p['remote']['working_directory'])
def read(path):return json.loads(path.read_text()) if path.exists() else None
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=dict(observed_at=datetime.now(timezone.utc).isoformat(),guard=read(gp/'guard-status.json'),progress=read(r/'progress.json'),report=read(r/'report.json'),manifest=read(r/'manifest.json'),disk_free_bytes=shutil.disk_usage(r if r.exists() else r.parent).free)
x['progress_modified_at']=(r/'progress.json').stat().st_mtime if (r/'progress.json').exists() else None
pins=x['manifest']['pins'] if x['manifest'] else p['production']['source_pins']
changed=[name for name,digest in pins['source'].items() if not (project/name).exists() or sha(project/name)!=digest]
engine=pins['readiness']['engine'];x['integrity']=dict(changed_sources=changed,engine_hash_matches=sha(pathlib.Path(engine['library']))==engine['library_sha256'],checkpoint_hash_errors=[],nonfinite=[],evaluation_failure_files=[],collection_failure_files=[],bad_outcomes=[])
report=x['report'] or {};cps=report.get('checkpoints',{})
for n,files in cps.items():
 for name,digest in files.items():
  path=r/'checkpoints'/('round-'+n.zfill(4))/name
  if not path.exists() or sha(path)!=digest:x['integrity']['checkpoint_hash_errors'].append([n,name])
paths=sorted((r/'checkpoints').glob('round-*/state.json')) if r.exists() else []
x['checkpoint']=read(paths[-1]) if paths else None
x['checkpoint_zero']=read(r/'checkpoints/round-0000/state.json')
def finite(v,path):
 if isinstance(v,float) and not math.isfinite(v):x['integrity']['nonfinite'].append(path)
 elif isinstance(v,dict):
  for k,z in v.items():finite(z,path+'.'+str(k))
 elif isinstance(v,list):
  for i,z in enumerate(v):finite(z,path+'.'+str(i))
finite(report,'report');finite(x['checkpoint'],'checkpoint')
x['integrity']['evaluation_failure_files']=[str(f) for f in (r/'evaluation').glob('round-*/opponent-*/failures/game-*.json')]
x['integrity']['collection_failure_files']=[str(f) for f in (r/'rollouts').glob('round-*/failures/*.json')]
count=0
for f in (r/'evaluation').glob('round-*/opponent-*/games/game-*.json'):
 row=read(f);count+=1
 if row.get('status') not in ('win','loss','draw'):x['integrity']['bad_outcomes'].append(str(f))
x['evaluation_games_recorded']=count
for f in (r/'rollouts').glob('round-*/results/*.json'):
 row=read(f)
 if row.get('status') not in ('win','loss','draw'):x['integrity']['bad_outcomes'].append(str(f))
g=x['guard'] or {};pid=g.get('child_pid');x['child_alive']=False
if pid:
 try:
  stat=pathlib.Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();x['child_alive']=stat[0] not in ('Z','X')
 except FileNotFoundError:pass
log=gp/'runner.log'
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-10000));x['log_tail']=f.read().decode(errors='replace').splitlines()[-16:]
else:x['log_tail']=[]
x['tmux_running']=subprocess.run(['tmux','has-session','-t',p['production']['tmux_session']],capture_output=True).returncode==0
print(json.dumps(x))
'''
r=subprocess.run([*d['remote']['ssh_argv_prefix'],shlex.join(['/usr/bin/python3','-c',code,json.dumps(d)])],capture_output=True,text=True,timeout=55)
if r.returncode:print(r.stderr);raise SystemExit(r.returncode)
x=json.loads(r.stdout)
def save(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)
history=BASE/'monitor-history';history.mkdir(exist_ok=True)
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
for name in ('monitor-state.json','latest-monitor-snapshot.json'):
 old=BASE/name
 if old.exists():(history/(stamp+'-'+name)).write_bytes(old.read_bytes())
save(BASE/'latest-monitor-snapshot.json',x)
previous=json.loads((BASE/'monitor-state.json').read_text()) if (BASE/'monitor-state.json').exists() else {}
g=x['guard'] or {};report=x['report'] or {};progress=x['progress'] or {};cp=x['checkpoint'] or {};integ=x['integrity'];clean=not any(integ[k] for k in ('changed_sources','checkpoint_hash_errors','nonfinite','evaluation_failure_files','collection_failure_files','bad_outcomes')) and integ['engine_hash_matches']
committed=report.get('completed_games',0);collected=committed
if progress.get('phase')=='collection':collected=max(collected,(progress['round']-1)*1000+progress.get('completed',0))
elif progress.get('phase') in ('gpu_update','holdout_validation'):collected=max(collected,progress['round']*1000)
state=dict(previous,observed_at=x['observed_at'],guard_status=g.get('status'),guard_reason=g.get('reason'),child_alive=x['child_alive'],progress=progress,latest_checkpoint=cp.get('round'),committed_training_rounds=len(report.get('rounds',[])),committed_training_games=committed,completed_collection_games=collected,evaluation_games_recorded=x['evaluation_games_recorded'],completed_evaluation_rounds=sorted(int(n) for n,e in report.get('evaluations',{}).items() if e.get('complete')),evaluation_scores={n:e['aggregate']['score'] for n,e in report.get('evaluations',{}).items() if e.get('complete')},expected_evaluation_games=d['protocol']['evaluation']['total_games'],available_memory_bytes=g.get('last_sample',{}).get('available_memory_bytes'),disk_free_bytes=x['disk_free_bytes'],integrity='passed' if clean else 'needs_review',last_progress_at=x['observed_at'] if progress!=previous.get('progress') else previous.get('last_progress_at',x['observed_at']),last_check_result='healthy_progress' if clean and x['child_alive'] and g.get('status')=='running' else 'needs_review')
save(BASE/'monitor-state.json',state)
d['status']=g.get('status','starting');d['production'].update(status=g.get('status','starting'),pid=g.get('child_pid'),started_at=g.get('started_at'),last_observed_at=x['observed_at'],last_progress=progress,child_alive=x['child_alive'],last_guard_sample=g.get('last_sample'),collected_games=collected,committed_training_rounds=len(report.get('rounds',[])),evaluation_games_recorded=x['evaluation_games_recorded']);save(p,d)
print(json.dumps(dict(observed_at=x['observed_at'],guard_status=g.get('status'),guard_reason=g.get('reason'),child_alive=x['child_alive'],progress=progress,latest_checkpoint=cp.get('round'),checkpoint_zero={k:(x['checkpoint_zero'] or {}).get(k) for k in ('round','optimizer_steps','critic_optimizer_steps')},architecture=report.get('config',{}).get('architecture'),committed_training_games=committed,available_memory_bytes=state['available_memory_bytes'],disk_free_bytes=state['disk_free_bytes'],integrity=integ,log_tail=x['log_tail'][-3:]),indent=2))
