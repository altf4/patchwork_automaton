"""One-shot operation of the authorized comparative-action pilot."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'hartford-learning-signal-diagnostic-2026-11-06'
BASE = '/home/altf4/benchmarks/hartford-counterfactual-credit-20261106'

def remote(code, payload, timeout=180):
    route = payload.get('remote') or payload.get('old', {}).get('remote')
    if route is None:
        raise ValueError('An authoritative SSH route is required')
    command = 'source ' + shlex.quote(route['environment_source']) + '\nexec ' + shlex.join([route['venv_python'], '-c', code])
    result = subprocess.run(route['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-c', command])],
                            input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr + '\n' + result.stdout)
    return json.loads(result.stdout)


START = r'''
import fcntl,hashlib,json,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
x=json.load(sys.stdin);base=Path(x['output'])
with (base/'admission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert json.loads(Path(x['remote_launch']).read_text())==x
 receipt=Path(x.get('start_receipt',base/'start-receipt.json'))
 assert not Path(x['guard']).exists() and not receipt.exists()
 assert shutil.disk_usage(base).free>=32*2**30
 available=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
 assert available>=3*1024**2
 for name,digest in x['operation_hashes'].items():
  with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=path.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(v=='examples.train_hartford_ppo' or v.endswith(('/probe.py','/run_diagnostic.py','/collect.py','/learn.py','/verify_hartford_imitation.py','/recovery_run.py','/evaluate.py','/run_suite.py','/redo_suite.py')) for v in a[1:]),str(path)
 subprocess.run(['tmux','new-session','-d','-s',x['session'],shlex.join(['/bin/bash',x['launcher']])],check=True)
 result=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),session=x['session'])
 with receipt.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
'''

STAGE = r'''
import base64,fcntl,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['old'];base=Path(p['base']);locks=[]
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
assert not base.exists(),'Pilot already staged'
guard=read(Path(old['guard'])/'guard-status.json')
assert guard['status']=='exited' and guard['guard_exit_code']==guard['child_exit_code']==0
assert sha(Path(old['output'])/'results-v1/result.json')==p['prior_result_sha256']
assert shutil.disk_usage(base.parent).free>=32*2**30
read_locks=old['read_locks']+[str(Path(old['output'])/'run.lock')]
try:
 for name in read_locks:
  f=open(name,'r');fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);locks.append(f)
 assert sha(old['preservation_manifest'])==old['preservation_sha256']
 pins=read(old['preservation_manifest']);pins.update(old['operation_hashes'])
 for name,digest in pins.items():assert sha(name)==digest,name
 pins.update({str(f):sha(f) for f in Path(old['output']).rglob('*') if f.is_file()})
 parent=Path(old['parent_checkpoint']);assert sha(parent/'policy.keras')==old['parent_policy_sha256']
 project=Path(old['project']);oldspec=read(Path(old['output'])/'spec.json')
 source={name:digest for name,digest in oldspec['protected_files'].items() if Path(name).is_relative_to(project)}
 assert len(source)>100,'Missing frozen source inventory'
 binding=Path(old['environment']['RUSTMAGE_ROOT'])/'python/rustmage.py'
 engine=dict(old['engine_files']);engine[str(binding)]=sha(binding)
 for name,digest in {**source,**engine}.items():assert sha(name)==digest,name
 pins.update(source);pins.update(engine)
 sys.path.insert(0,str(project/'src'))
 from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
 decks=sorted(HARTFORD_DECKS);assert len(decks)==10
 base.mkdir();(base/'ops').mkdir();(base/'launch-v1').mkdir()
 for name,body in p['files'].items():
  with (base/'ops'/name).open('xb') as f:f.write(base64.b64decode(body))
 manifest=base/'prior-experiment-preservation.json';write(manifest,pins)
 protected={str(f):sha(f) for f in parent.iterdir() if f.is_file()}
 protected.update(source);protected.update(engine);protected.update({str(f):sha(f) for f in (base/'ops').iterdir()})
 output=base/'results-v1';learning=output/'learning'
 spec=dict(schema=1,project=str(project),parent_checkpoint=str(parent),parent_policy_sha256=old['parent_policy_sha256'],
  deck_ids=decks,workers=16,inference_replicas=4,dataset=str(output/'collection/dataset.json'),
  protected_files=protected,bootstrap_seed=842611060000,bootstrap_resamples=4000,production_updates=0)
 write(base/'spec.json',spec)
 env=dict(old['environment']);env['PYTHONPATH']=':'.join(map(str,[base/'ops',project/'src',project/'tests',project]))
 python=old['remote']['venv_python']
 phases=[dict(name='focused-tests',command=[python,'-m','unittest','discover','-s',str(base/'ops'),'-p','test_*.py'],timeout_seconds=600)]
 for phase,destination,timeout in [('acceptance',base/'acceptance-v1',3600),('collect',output/'collection',36000)]:
  phases.append(dict(name=phase,command=[python,'-u',str(base/'ops/collect.py'),'--spec',str(base/'spec.json'),'--output',str(destination),'--phase',phase],timeout_seconds=timeout))
 common=[python,'-u',str(base/'ops/learn.py'),'--spec',str(base/'spec.json'),'--output',str(learning)]
 phases.append(dict(name='prepare',command=common+['--phase','prepare'],timeout_seconds=1800))
 for branch in ['anchor','counterfactual']:
  phases.append(dict(name='fit-'+branch,command=common+['--phase','fit','--branch',branch],timeout_seconds=1800))
 phases.append(dict(name='analyze',command=common+['--phase','analyze'],timeout_seconds=1800))
 launch=dict(schema=1,status='prepared',output=str(base),project=str(project),remote=old['remote'],environment=env,
  engine_files=engine,source_hashes=source,prior_launch_sha256=p['prior_launch_sha256'],prior_result_sha256=p['prior_result_sha256'],
  parent_checkpoint=str(parent),parent_policy_sha256=old['parent_policy_sha256'],preservation_manifest=str(manifest),
  preservation_sha256=sha(manifest),preserved_files=len(pins),read_locks=read_locks,phases=phases,
  guard=str(base/'guard-v1'),session='hartford-counterfactual-credit-20261106',launcher=str(base/'launch-v1/launcher.sh'),
  remote_launch=str(base/'launch.json'),result_path=str(learning/'result.json'),production_updates=0,
  root_attempts=200,acceptance_root_attempts=10,max_continuations=25600,max_acceptance_continuations=160)
 write(base/'launch-v1/command.json',[python,'-u',str(base/'ops/run_diagnostic.py'),'--launch',launch['remote_launch']])
 argv=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',launch['guard'],'--command',str(base/'launch-v1/command.json'),'--cwd',str(project),'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
 launch['guard_command']=argv
 script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(argv)+' > '+shlex.quote(str(base/'launch-v1/supervisor.log'))+' 2>&1\n'
 with Path(launch['launcher']).open('x') as f:f.write(script)
 launch['operation_hashes']={str(f):sha(f) for f in list((base/'ops').iterdir())+[base/'spec.json',base/'launch-v1/command.json',Path(launch['launcher'])]}
 write(base/'launch.json',launch)
 print(json.dumps(launch))
finally:
 for f in locks:f.close()
'''

STATUS = r'''
import json,shutil,sys
from datetime import datetime,timezone
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard'])
def read(p):return json.loads(p.read_text()) if p.exists() else None
spec_path=Path(x.get('spec',b/'spec.json'));spec=read(spec_path)
control=Path(x.get('control',b/'launch-v1'));failure=Path(x.get('failure_path',b/'failure.json'))
acceptance=Path(x.get('acceptance_dataset',b/'acceptance-v1/dataset.json'))
log=g/'runner.log';counts={}
for dataset in (acceptance,Path(spec['dataset'])):
 folder=dataset.parent;relative=str(folder.relative_to(b))
 counts[relative]=dict(roots=len(list(folder.glob('roots/*/root.json'))),outcomes=len(list(folder.glob('roots/**/outcome.json'))),dataset=dataset.exists())
print(json.dumps(dict(observed_at=datetime.now(timezone.utc).isoformat(),guard=read(g/'guard-status.json'),failure=read(failure),
 preservation_audit=read(b/'preservation-audit.json'),memory=[s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','MemTotal:'))],
 disk_free_gib=shutil.disk_usage(b).free/2**30,log_tail=log.read_text(errors='replace')[-12000:] if log.exists() else '',counts=counts,
 completed_phases=[read(p) for p in sorted(control.glob('phase-*.json'))],result_exists=Path(x['result_path']).exists(),
 control=str(control),failure_path=str(failure),startup_recovery=x.get('startup_recovery'),relay_recovery=x.get('relay_recovery'),analysis_recovery=x.get('analysis_recovery'))))
'''

FETCH = r'''
import base64,hashlib,json,os,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard'])
os.environ.update(x['environment'])
sys.path[:0]=x['environment']['PYTHONPATH'].split(':')
from audit import audit_result,sha,read,verify
audit=audit_result(x,require_guard_exit=True)
spec_path=Path(x.get('spec',b/'spec.json'));spec=read(spec_path)
control=Path(x.get('control',b/'launch-v1'));learning=Path(x.get('learning_output',Path(x['result_path']).parent))
acceptance=Path(x.get('acceptance_dataset',b/'acceptance-v1/dataset.json'));collection=Path(spec['dataset'])
preserved=read(b/'preservation-audit.json');assert preserved['status']=='passed' and preserved['original_experiment_unchanged']
assert preserved['result_sha256']==sha(x['result_path']) and preserved['result_audit_sha256']==sha(b/'result-audit.json')
verify(read(x['preservation_manifest']));verify(x['operation_hashes'])
files=[b/'preservation-audit.json',b/'result-audit.json',spec_path,g/'guard-status.json',g/'host-memory-samples.jsonl',g/'runner.log']+list(control.glob('phase-*.json'))
files += [p for p in learning.rglob('*.json') if 'checkpoints' not in p.parts]
files += [acceptance,collection,Path(x['result_path'])]
for recovery_key in ('startup_recovery','relay_recovery','analysis_recovery'):
 recovery=x.get(recovery_key)
 if not recovery:continue
 files += [Path(recovery[k]) for k in ('amendment','resolved_failure_path','original_guard_status','original_launch_archive','original_inventory','test_result')]
 files += [Path(p) for p in read(recovery['test_result'])['log_hashes']]
 files += [Path(recovery[k]) for k in ('stop_receipt','stop_signal_receipt','frozen_api_inspection') if k in recovery]
 files += [Path(p) for p in recovery.get('failed_attempt_files',{})]
 files += [Path(p) for p in recovery.get('preserved_validation_evidence',{})]
 files += [Path(p) for p in recovery.get('historical_completed_phases',{})]
samples=[json.loads(s) for s in (g/'host-memory-samples.jsonl').read_text().splitlines()]
roots=tuple(dict.fromkeys((learning.parent,acceptance.parent,Path(x['result_path']).parent,collection.parent)))
artifact_paths={p for folder in roots for p in folder.rglob('*') if p.is_file()}
audit.update(preserved_files=preserved['after_files'],min_available_gib=min(s['available_memory_bytes'] for s in samples)/2**30,
 artifacts={str(p.relative_to(b)):sha(p) for p in sorted(artifact_paths)})
print(json.dumps(dict(audit=audit,files={str(p.relative_to(b)):dict(sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode()) for p in dict.fromkeys(files)})))
'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('stage','start','status','fetch'));args=parser.parse_args()
    if args.action=='stage':
        assert not (HERE/'launch.json').exists(),'Already staged locally'
        old=json.loads((OLD/'launch.json').read_text());completion=json.loads((OLD/'completion.json').read_text())
        assert completion['status']=='complete'
        names=('collect.py','test_collect.py','learn.py','test_learn.py','test_protocol.py','report.py','protocol.md','run_diagnostic.py','audit.py','manage.py','review-design.json','review-operations.json')
        payload=dict(old=old,base=BASE,prior_launch_sha256=hashlib.sha256((OLD/'launch.json').read_bytes()).hexdigest(),
            prior_result_sha256=completion['result_sha256'],files={n:base64.b64encode((HERE/n).read_bytes()).decode() for n in names})
        result=remote(STAGE,payload,1800)
        with (HERE/'launch.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
        print(json.dumps({k:result[k] for k in ('status','output','preserved_files')},indent=2));return
    launch=json.loads((HERE/'launch.json').read_text())
    result=remote({'start':START,'status':STATUS,'fetch':FETCH}[args.action],launch,1800)
    if args.action=='fetch':
        for name,value in result['files'].items():
            path=HERE/'evidence'/name;path.parent.mkdir(parents=True,exist_ok=True);data=base64.b64decode(value['data'])
            assert hashlib.sha256(data).hexdigest()==value['sha256']
            if path.exists():assert path.read_bytes()==data
            else:
                with path.open('xb') as f:f.write(data)
        result['audit']['fetched_files']={n:v['sha256'] for n,v in result['files'].items()}
        path=HERE/'audit.json';data=json.dumps(result['audit'],indent=2,sort_keys=True)+'\n'
        if path.exists():assert path.read_text()==data
        else:
            with path.open('x') as f:f.write(data)
        print(json.dumps({k:result['audit'][k] for k in ('status','preserved_files','min_available_gib','result_status')},indent=2));return
    path=HERE/(Path(launch.get('start_receipt','start-receipt.json')).name if args.action=='start' else 'latest-status.json')
    if path.exists():
        import time
        archive=HERE/'monitor-history';archive.mkdir(exist_ok=True)
        with (archive/(str(time.time_ns())+'-'+path.name)).open('xb') as f:f.write(path.read_bytes())
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

