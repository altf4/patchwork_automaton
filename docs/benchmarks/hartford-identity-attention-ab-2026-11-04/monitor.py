"""Read-only A/B health observation, with archived local observations."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess

BASE = Path(__file__).resolve().parent
REMOTE = r'''
import hashlib,json,math,os,shutil,sys
from pathlib import Path
from datetime import datetime,timezone
s=json.loads(sys.stdin.read());sys.path.insert(0,str(Path(s['evaluation']['script']).parent))
from audit_training import verify_static,finite_checkpoint,validate_matched_configs,opponent_conversion_record,arm_source_project,verify_attention_redo
def read(p):return json.loads(p.read_text()) if p.exists() else None
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
base=Path(s['remote_launch']).parent;guard=Path(s['guard']);errors=[]
suite_progress=Path(s.get('suite_progress',str(Path(s['control'])/'suite-progress.json') if s.get('attention_redo') is not None else str(base/'progress.json')))
try:checked=verify_static(s);validate_matched_configs(s)
except Exception as e:checked=0;errors.append(str(e))
x=dict(observed_at=datetime.now(timezone.utc).isoformat(),guard=read(guard/'guard-status.json'),
 progress=read(suite_progress),arms={},preserved_files_checked=checked,
 memavailable_bytes=int(next(z.split()[1] for z in Path('/proc/meminfo').read_text().splitlines() if z.startswith('MemAvailable:')))*1024,
 disk_free_bytes=shutil.disk_usage(base).free)
if s.get('attention_redo') is not None:
 try:x['attention_redo']=verify_attention_redo(s)
 except Exception as e:errors.append('attention redo:'+str(e))
def finite(v,path):
 if isinstance(v,float) and not math.isfinite(v):errors.append('nonfinite:'+path)
 elif isinstance(v,dict):
  for k,z in v.items():finite(z,path+'.'+str(k))
 elif isinstance(v,list):
  for i,z in enumerate(v):finite(z,path+'.'+str(i))
for name,arm in s['arms'].items():
 root=Path(arm['output']);report=read(root/'report.json') or {};finite(report,name)
 if report.get('config')!=arm['config']:errors.append(name+':config changed')
 if s.get('attention_redo') is not None:
  try:
   from examples.train_hartford_ppo import source_manifest
   manifest=read(root/'manifest.json')
   if manifest['pins']['source']!=source_manifest(arm_source_project(s,name)):raise ValueError('Historical arm source pin changed')
   if manifest['pins']['readiness']['engine']!=s['engine']:raise ValueError('Arm engine pin changed')
  except Exception as e:errors.append(name+':'+str(e))
 try:
  initial=root/'checkpoints/round-0000'
  if name=='attention':
   state=read(initial/'state.json');transfer=root/'attention-transfer.json'
   if not transfer.is_file() or sha(transfer)!=state.get('attention_transfer_sha256'):raise ValueError('Initial attention transfer evidence changed')
  proof=arm['initial_transfer_audit']
  if sha(Path(proof['record']))!=proof['record_sha256']:raise ValueError('Initial provenance evidence changed')
  conversions=list((root/'attention-opponents').glob('*.json'))
  if conversions:
   if name!='attention':raise ValueError('Control unexpectedly converted opponents')
   acceptance=read(Path(s.get('acceptance_output',base/'acceptance-v1'))/'result.json')
   for record_path in conversions:
    version=record_path.stem
    if version not in ('1025','1050','1075'):raise ValueError('Unexpected converted opponent')
    accepted=acceptance['opponent_conversion_proofs'][version]
    expected=opponent_conversion_record(arm['config'],version,accepted['proof'],accepted['derived_weights_sha256'])
    if read(record_path)!=expected:raise ValueError('Converted-opponent proof differs from guarded acceptance')
  for fn,digest in arm['initial_checkpoint_hashes'].items():
   if sha(initial/fn)!=digest:raise ValueError('Initial checkpoint changed')
 except Exception as e:errors.append(name+':'+str(e))
 info=dict(status=report.get('status'),completed_games=report.get('completed_games',0),
  error=report.get('error'),progress=read(root/'progress.json'),rounds=len(report.get('rounds',[])),
  latest_rounds=[{k:r.get(k) for k in ('round','collection_seconds','update_seconds','validation_seconds','opponent_games','update','validation')} for r in report.get('rounds',[])[-3:]])
 for number,files in report.get('checkpoints',{}).items():
  for fn,digest in files.items():
   p=root/'checkpoints'/('round-'+number.zfill(4))/fn
   if not p.exists() or sha(p)!=digest:errors.append('checkpoint:'+str(p))
 latest=read(root/'checkpoints/latest.json')
 if latest:
  cp=root/'checkpoints'/latest['checkpoint']
  try:info['finite_model_datasets']=finite_checkpoint(cp,arm['config']['architecture'])
  except Exception as e:errors.append(name+':'+str(e))
  state=read(cp/'state.json');info['checkpoint']={k:state.get(k) for k in ('round','optimizer_steps','critic_optimizer_steps','lineage_checkpoint')}
 for row in report.get('rounds',[]):
  p=Path(row['games_file'])
  if not p.exists() or sha(p)!=row['games_sha256']:errors.append('game summaries:'+str(p))
  if (row['training_games'],row['validation_games'])!=(800,200):errors.append(name+':partition')
 if report.get('evaluations') or not report.get('config',{}).get('skip_evaluations'):errors.append(name+':unexpected training evaluations')
 results=list((root/'rollouts').glob('round-*/results/game-*.json'))
 info['durable_unpruned_results']=len(results)
 info['failures']=[str(p) for p in (root/'rollouts').glob('round-*/failures/*.json')]
 if info['failures']:errors.append(name+':failed games')
 if report.get('status')=='failed':errors.append(name+':'+str(report.get('error')))
 x['arms'][name]=info
x['evaluations']={}
for comparison,panel in s['evaluations'].items():
 ev=Path(panel['output']);info=dict(progress=read(ev/'progress.json'),summary=read(ev/'summary.json'),
  failures=[str(p) for p in (ev/'failures').glob('*.json')],durable_games=0,handoffs=len(list((ev/'handoffs').glob('*.json'))))
 if (ev/'manifest.json').exists():
  try:
   from evaluate import load_results,load_handoffs,verify_files,protocol,schedule,value_sha,input_manifest,validate_handoff_publication
   from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
   em=read(ev/'manifest.json');verify_files(em['files'])
   expected=input_manifest(s,comparison);planned=schedule(expected['config'],HARTFORD_DECKS,expected['models'][expected['config']['opponent']]['sha256'])
   expected['schedule_sha256']=value_sha(planned)
   if expected!=em or read(ev/'schedule.json')!=planned:raise ValueError('Endpoint manifest/schedule differs from current pins')
   results=load_results(ev,planned);handoffs=load_handoffs(ev,planned)
   for index,row in results.items():
    if index not in handoffs:raise ValueError('Published game is missing original handoff')
    validate_handoff_publication(row,handoffs[index])
   info['durable_games']=len(results)
  except Exception as e:errors.append(comparison+':'+str(e))
 if info['failures']:errors.append(comparison+':failed attempts')
 x['evaluations'][comparison]=info
x['evaluation_durable_games']=sum(v['durable_games'] for v in x['evaluations'].values())
x['evaluation_progress']={k:v['progress'] for k,v in x['evaluations'].items()}
x['evaluation_failures']=[p for v in x['evaluations'].values() for p in v['failures']]
log=guard/'runner.log';x['log_bytes']=log.stat().st_size if log.exists() else 0
if log.exists():
 with log.open('rb') as f:f.seek(max(0,x['log_bytes']-16000));x['log_tail']=f.read().decode(errors='replace').splitlines()[-25:]
samples=[]
if (guard/'host-memory-samples.jsonl').exists():
 for line in (guard/'host-memory-samples.jsonl').read_text().splitlines():
  try:samples.append(json.loads(line))
  except json.JSONDecodeError:pass
x['resource_history']=dict(samples=len(samples),minimum_available_bytes=min((v['available_memory_bytes'] for v in samples),default=None),maximum_low_memory_seconds=max((v['low_memory_seconds'] for v in samples),default=0))
g=x['guard'] or {};pid=g.get('child_pid');x['owned_child_alive']=False
try:
 command=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')
 scripts=[v.encode() for v in s.get('command_argv',[]) if v.endswith('.py')]
 if not scripts:scripts=[s.get('orchestration_script',str(Path(s['evaluation']['script']).with_name('run_suite.py'))).encode()]
 x['owned_child_alive']=any(script in command for script in scripts)
except (FileNotFoundError,ProcessLookupError):pass
if g.get('guard_exit_code') not in (None,0):errors.append('guard:'+str(g))
x['integrity_errors']=errors;print(json.dumps(x))
'''


def main():
    launch = json.loads((BASE / 'launch.json').read_text())
    prior = json.loads((BASE / 'monitor-state.json').read_text()) if (BASE / 'monitor-state.json').exists() else {}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    history = BASE / 'monitor-history'; history.mkdir(exist_ok=True)
    for name in ('monitor-state.json', 'latest-monitor-snapshot.json'):
        if (BASE / name).exists():shutil.copy2(BASE / name, history / (stamp + '-' + name))
    env = launch['environment']
    command = shlex.join(['env', *[f'{k}={v}' for k,v in env.items()], launch['remote']['venv_python'], '-c', REMOTE])
    result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [command], input=json.dumps(launch),
                            text=True, capture_output=True, timeout=180, check=True)
    snapshot = json.loads(result.stdout)
    (BASE / 'latest-monitor-snapshot.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    signature = dict(arms={k:[v['completed_games'],v['durable_unpruned_results']] for k,v in snapshot['arms'].items()},
                     log_bytes=snapshot['log_bytes'],evaluations={k:[v['durable_games'],v['handoffs'],v['progress']] for k,v in snapshot['evaluations'].items()})
    changed = signature != prior.get('progress_signature')
    last_change = snapshot['observed_at'] if changed else prior.get('last_progress_at',snapshot['observed_at'])
    state = dict(observed_at=snapshot['observed_at'],progress_signature=signature,last_progress_at=last_change,
                 progress_changed=changed,integrity_errors=snapshot['integrity_errors'],
                 guard=snapshot['guard'],previous_observed_at=prior.get('observed_at'),
                 last_alert=prior.get('last_alert'))
    (BASE / 'monitor-state.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,indent=2))


if __name__ == '__main__':main()
