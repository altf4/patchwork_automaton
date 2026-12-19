"""Read-only learning-path monitor. Does not replay games or restart a run."""
import json,pathlib,subprocess,shlex,shutil
from datetime import datetime,timezone
BASE=pathlib.Path(__file__).resolve().parent
p=BASE/'launch.json';launch=json.loads(p.read_text())
if (BASE/'monitor-state.json').exists():
 history=BASE/'monitor-history';history.mkdir(exist_ok=True);shutil.copyfile(BASE/'monitor-state.json',history/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-state-before.json'))
code=r'''
import json,pathlib,sys,hashlib,os,math,shutil
from datetime import datetime,timezone
p=json.loads(sys.argv[1]);root=pathlib.Path(p['output']);guard=pathlib.Path(p['guard'])
def read(path):return json.loads(path.read_text()) if path.exists() else None
def sha(path):
 with pathlib.Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=dict(observed_at=datetime.now(timezone.utc).isoformat(),guard=read(guard/'guard-status.json'),progress=read(root/'results/progress.json'),result=read(root/'results/summary.json'),manifest=read(root/'results/manifest.json'),disk_free_bytes=shutil.disk_usage(root).free)
prov=read(root/'provenance.json');bad=[name for name,want in prov['files'].items() if sha(root/name)!=want]
x['integrity']=dict(changed_files=bad,failed_game_files=[str(f) for f in (root/'results').glob('opponent-*/failures/*.json')],bad_outcomes=[],nonfinite=[])
x['recorded_games']={};x['completed_comparisons']={}
for n in p['opponent_checkpoints']:
 directory=root/'results'/('opponent-'+str(n).zfill(4));games=list((directory/'games').glob('*.json'));x['recorded_games'][str(n)]=len(games)
 for f in games:
  row=read(f)
  if row.get('status') not in ('win','loss','draw'):x['integrity']['bad_outcomes'].append(str(f))
 summary=read(directory/'summary.json')
 if summary:x['completed_comparisons'][str(n)]=summary

def finite(v,path='result'):
 if isinstance(v,float) and not math.isfinite(v):x['integrity']['nonfinite'].append(path)
 elif isinstance(v,dict):
  for k,z in v.items():finite(z,path+'.'+str(k))
 elif isinstance(v,list):
  for k,z in enumerate(v):finite(z,path+'.'+str(k))
finite(x['result']);g=x['guard'] or {};x['child_alive']=False
if g.get('child_pid'):
 try:x['child_alive']=pathlib.Path('/proc',str(g['child_pid']),'stat').read_text().rsplit(')',1)[1].split()[0] not in ('Z','X')
 except FileNotFoundError:pass
log=guard/'runner.log'
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-5000));x['log_tail']=f.read().decode(errors='replace').splitlines()[-10:]
else:x['log_tail']=[]
print(json.dumps(x))
'''
r=subprocess.run([*launch['remote']['ssh_argv_prefix'],shlex.join(['/usr/bin/python3','-c',code,json.dumps(launch)])],capture_output=True,text=True,timeout=55)
if r.returncode:print(r.stderr);raise SystemExit(r.returncode)
x=json.loads(r.stdout)
def save(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
save(BASE/'latest-snapshot.json',x)
prev=json.loads((BASE/'monitor-state.json').read_text()) if (BASE/'monitor-state.json').exists() else {}
clean=not any(x['integrity'].values());g=x['guard'] or {};complete=bool(x['result'] and x['result'].get('complete'))
state=dict(prev,observed_at=x['observed_at'],progress=x['progress'],total_recorded_games=sum(x['recorded_games'].values()),recorded_games=x['recorded_games'],completed_opponents=sorted(map(int,x['completed_comparisons'])),scores={n:v['summary']['score'] for n,v in x['completed_comparisons'].items()},win_rates={n:v['summary']['win_rate'] for n,v in x['completed_comparisons'].items()},guard_status=g.get('status'),guard_reason=g.get('reason'),child_alive=x['child_alive'],available_memory_bytes=g.get('last_sample',{}).get('available_memory_bytes'),disk_free_bytes=x['disk_free_bytes'],integrity='passed' if clean else 'failed',complete=complete,last_progress_at=x['observed_at'] if x['progress']!=prev.get('progress') else prev.get('last_progress_at',x['observed_at']))
save(BASE/'monitor-state.json',state);launch['status']='complete_pending_audit' if complete else g.get('status','starting');launch['last_observed_at']=x['observed_at'];launch['last_progress']=x['progress'];launch['total_recorded_games']=state['total_recorded_games'];save(p,launch)
print(json.dumps(dict(guard_status=g.get('status'),child_alive=x['child_alive'],progress=x['progress'],recorded_games=x['recorded_games'],scores=state['scores'],available_memory_gib=(state['available_memory_bytes'] or 0)/1024**3,integrity=x['integrity'],complete=complete,log_tail=x['log_tail'][-3:] if g.get('status')=='running' else x['log_tail']),indent=2))
