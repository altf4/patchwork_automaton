"""Read-only monitor for the separate post-200k evaluation panels."""
import json,pathlib,subprocess,shlex
from datetime import datetime,timezone
BASE=pathlib.Path(__file__).resolve().parent
p=json.loads((BASE/'launch.json').read_text())
code=r'''import pathlib,json,sys,hashlib,shutil,math
from datetime import datetime,timezone
p=json.loads(sys.argv[1]);r=pathlib.Path(p['output']);gp=pathlib.Path(p['guard'])
def read(path):return json.loads(path.read_text()) if path.exists() else None
def sha(path):
 with pathlib.Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
g=read(gp/'guard-status.json');provenance=read(r/'provenance.json');bad=[]
for name,want in provenance['files'].items():
 if not (r/name).is_file() or sha(r/name)!=want:bad.append(name)
assert sha(r/'provenance.json')==p['provenance_sha256']
x=dict(observed_at=datetime.now(timezone.utc).isoformat(),guard=g,progress=read(r/'progress.json'),result=read(r/'summary.json'),disk_free_bytes=shutil.disk_usage(r).free,integrity=dict(changed_files=bad,failures=[],bad_outcomes=[]),panels={})
for label,total in (('pair',4000),('baseline',3600)):
 root=r/label/'results';paths=list((root/'games').glob('*.json'));failures=list((root/'failures').glob('*.json'));x['integrity']['failures'] += [str(f) for f in failures]
 for f in paths:
  row=read(f)
  if row.get('status') not in ('win','loss','draw'):x['integrity']['bad_outcomes'].append(str(f))
 x['panels'][label]=dict(recorded_games=len(paths),total_games=total,progress=read(root/'progress.json'),summary=read(root/'summary.json'))
x['child_alive']=False
try:x['child_alive']=pathlib.Path('/proc',str(g['child_pid']),'stat').read_text().rsplit(')',1)[1].split()[0] not in ('Z','X')
except (FileNotFoundError,KeyError):pass
log=gp/'runner.log'
with log.open('rb') as f:f.seek(max(0,log.stat().st_size-3500));x['log_tail']=f.read().decode(errors='replace').splitlines()[-6:]
samples=[json.loads(line) for line in (gp/'host-memory-samples.jsonl').read_text().splitlines()];x['minimum_available_memory_bytes']=min(z['available_memory_bytes'] for z in samples);x['memory_guard_breaches']=sum(z['low_memory_seconds']>0 for z in samples)
print(json.dumps(x))'''
r=subprocess.run([*p['remote']['ssh_argv_prefix'],shlex.join(['/usr/bin/python3','-c',code,json.dumps(p)])],capture_output=True,text=True,timeout=55)
if r.returncode:print(r.stderr);raise SystemExit(r.returncode)
x=json.loads(r.stdout);history=BASE/'monitor-history';history.mkdir(exist_ok=True);stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
for name in ('latest-snapshot.json','monitor-state.json'):
 f=BASE/name
 if f.exists():(history/(stamp+'-'+name)).write_bytes(f.read_bytes())
(BASE/'latest-snapshot.json').write_text(json.dumps(x,indent=2)+'\n');state=dict(observed_at=x['observed_at'],guard_status=x['guard']['status'],child_alive=x['child_alive'],panels={k:dict(recorded_games=v['recorded_games'],total_games=v['total_games'],progress=v['progress'],complete=bool(v['summary'])) for k,v in x['panels'].items()},integrity=x['integrity'],available_memory_bytes=x['guard'].get('last_sample',{}).get('available_memory_bytes'),minimum_available_memory_bytes=x['minimum_available_memory_bytes'],disk_free_bytes=x['disk_free_bytes'],memory_guard_breaches=x['memory_guard_breaches']);(BASE/'monitor-state.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(dict(state,log_tail=x['log_tail'][-3:] if x['guard']['status']=='running' else x['log_tail']),indent=2))
