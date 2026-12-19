"""Prepare once, launch once, inspect, and fetch the bounded imitation test."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OLD = HERE.parent / 'hartford-identity-adam-ab-2026-11-05'
ENTROPY = HERE.parent / 'hartford-entropy-diagnostic-2026-11-06'
BASE = '/home/altf4/benchmarks/hartford-imitation-verification-20261106'
POLICY_SHA = '3fb46c35afa23cc84d07fb913b28f835213df987a93256686cd51b573761a02c'


def remote(code, payload, timeout=180):
    old = json.loads((OLD / 'launch.json').read_text())
    route = old['remote']
    shell = 'source ' + shlex.quote(route['environment_source']) + '\nexec ' + shlex.join(['python3', '-c', code])
    result = subprocess.run(route['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-c', shell])],
                            input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr + '\n' + result.stdout)
    return json.loads(result.stdout)


STAGE = r'''
import base64,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['old'];base=Path(p['base']);project=base/'project-v1'
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
assert not base.exists(),'Diagnostic output already exists'
assert shutil.disk_usage(base.parent).free>=32*2**30
for prior in (old,p['entropy']):
 g=json.loads((Path(prior['guard'])/'guard-status.json').read_text())
 assert g['guard_exit_code']==0 and g['child_exit_code']==0
entropy=p['entropy'];preserved_path=Path(entropy['preservation_manifest'])
assert sha(preserved_path)==entropy['preservation_sha256']
pins=json.loads(preserved_path.read_text())
pins[str(preserved_path)]=sha(preserved_path)
for name,digest in pins.items():assert sha(name)==digest,name
for name,digest in old['source_hashes'].items():assert sha(Path(old['project'])/name)==digest,name
for name,digest in old['engine_files'].items():
 assert sha(name)==digest,name
 pins[name]=digest
parent=Path(old['arms']['inherited']['output'])/'checkpoints/round-0010'
assert sha(parent/'policy.keras')==p['policy_sha256']
for f in parent.iterdir():
 if f.is_file():pins[str(f)]=sha(f)
base.mkdir();(base/'ops').mkdir();(base/'launch-v1').mkdir()
shutil.copytree(old['project'],project,symlinks=True)
for name,data in p['overlays'].items():
 path=project/name;path.parent.mkdir(parents=True,exist_ok=True)
 assert not path.exists(),'Overlay would replace existing source: '+name
 with path.open('xb') as f:f.write(base64.b64decode(data))
for name,data in p['operations'].items():
 with (base/'ops'/name).open('xb') as f:f.write(base64.b64decode(data))
shutil.copytree(parent,base/'inputs/parent')
write(base/'preservation.json',pins)
source={str(f):sha(f) for f in project.rglob('*') if f.is_file()}
source.update({str(f):sha(f) for f in (base/'inputs/parent').iterdir() if f.is_file()})
env=dict(old['environment']);env['PYTHONPATH']=':'.join(str(project/x) for x in ('src','tests',''))
python=old['remote']['venv_python'];driver=str(project/'examples/verify_hartford_imitation.py')
phases=[dict(name='focused-tests',command=[python,'-m','unittest','test_hartford_baselines','test_standard_baselines.StandardBaselineIntentTests','test_hartford_imitation_verification'],timeout_seconds=600)]
for label,smoke,seed,eval_seed in [('acceptance-v1',True,742611060000,752611060000),('results-v1',False,722611060000,732611060000)]:
 common=[python,'-u',driver,'--output',str(base/label),'--parent',str(base/'inputs/parent/policy.keras'),'--parent-sha256',p['policy_sha256'],'--games','2000','--epochs','5','--batch','512','--learning-rate','0.0003','--seed',str(seed),'--eval-seed',str(eval_seed),'--workers','48','--eval-games','400']
 if smoke:common+=['--smoke']
 for phase in ('collect','train','evaluate'):
  phases.append(dict(name=label+'-'+phase,command=common+['--phase',phase],timeout_seconds=1800 if phase=='train' else 3600))
phases.append(dict(name='semantic-audit',command=[python,'-u',str(base/'ops/audit_results.py'),'--launch',str(base/'launch.json')],timeout_seconds=1800))
launch=dict(schema=1,status='prepared',output=str(base),project=str(project),source_origin=old['project'],remote=old['remote'],environment=env,guard=str(base/'guard-v1'),session='hartford-imitation-verification-20261106',launcher=str(base/'launch-v1/launcher.sh'),remote_launch=str(base/'launch.json'),preservation_manifest=str(base/'preservation.json'),preservation_sha256=sha(base/'preservation.json'),preserved_files=len(pins),read_locks=[str(Path(old['arms'][a]['output'])/'run.lock') for a in ('inherited','fresh')],parent_checkpoint=str(parent),parent_policy_sha256=p['policy_sha256'],parent_lineage=210,parent_exposure=450000,phases=phases,engine=old['engine'],engine_files=old['engine_files'],source_hashes=source)
write(base/'launch-v1/command.json',[python,'-u',str(base/'ops/run_verification.py'),'--launch',launch['remote_launch']])
guard=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',launch['guard'],'--command',str(base/'launch-v1/command.json'),'--cwd',str(project),'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(guard)+' > '+shlex.quote(str(base/'launch-v1/supervisor.log'))+' 2>&1\n'
with Path(launch['launcher']).open('x') as f:f.write(script)
launch['guard_command']=guard
launch['operation_hashes']=dict(source)
launch['operation_hashes'].update({str(f):sha(f) for f in list((base/'ops').iterdir())+[base/'launch-v1/command.json',Path(launch['launcher'])]})
write(base/'launch.json',launch)
print(json.dumps(launch))
'''

START = r'''
import fcntl,hashlib,json,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output'])
with (b/'admission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert json.loads(Path(x['remote_launch']).read_text())==x
 assert not Path(x['guard']).exists() and not (b/'start-receipt.json').exists()
 assert shutil.disk_usage(b).free>=32*2**30
 available=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
 assert available>=3*1024**2
 for name,digest in x['operation_hashes'].items():
  with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=path.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(a=='examples.train_hartford_ppo' or a.endswith(('/verify_hartford_imitation.py','/probe.py','/run_diagnostic.py','/evaluate.py','/run_suite.py','/redo_suite.py')) for a in args[1:]),'Owned task active: '+str(path)
 subprocess.run(['tmux','new-session','-d','-s',x['session'],shlex.join(['/bin/bash',x['launcher']])],check=True)
 receipt=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),session=x['session'])
 with (b/'start-receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
 print(json.dumps(receipt))
'''

STATUS = r'''
import json,shutil,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard']);c=Path(x.get('phase_directory',b));selected=Path(x.get('results_directory',b/'results-v1'))
def read(p):return json.loads(p.read_text()) if p.exists() else None
log=g/'runner.log'
print(json.dumps(dict(guard=read(g/'guard-status.json'),failure=read(Path(x.get('failure_path',b/'failure.json'))),preservation_audit=read(Path(x.get('preservation_audit',b/'preservation-audit.json'))),memory=[s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','MemTotal:'))],disk_free_gib=shutil.disk_usage(b).free/2**30,log_tail=log.read_text(errors='replace')[-16000:] if log.exists() else '',completed_phases=[read(p) for p in sorted(c.glob('phase-*.json'))],durable={n.name:dict(teacher=len(list((n/'teacher-games').glob('game-*/outcome.json'))),evaluation={s:len(list((n/('evaluation-'+s)/'outcomes').glob('game-*.json'))) for s in ('initial','final')}) for n in (b/'acceptance-v1',selected)})))
'''

FETCH = r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard']);c=Path(x.get('phase_directory',b));selected=Path(x.get('results_directory',b/'results-v1'))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
guard=json.loads((g/'guard-status.json').read_text())
assert guard['status']=='exited' and guard['guard_exit_code']==0 and guard['child_exit_code']==0
assert guard['limits']['min_available_mib']==1536 and guard['limits']['memory_grace_seconds']==5
assert not Path(x.get('failure_path',b/'failure.json')).exists()
assert len(list(c.glob('phase-*.json')))==x.get('expected_phase_count',8)
semantic_path=Path(x.get('results_audit',b/'results-audit.json'))
semantic=json.loads(semantic_path.read_text());assert semantic['status']=='passed'
preservation_path=Path(x.get('preservation_audit',b/'preservation-audit.json'))
audit=json.loads(preservation_path.read_text());assert audit['status']=='passed' and audit['original_experiment_unchanged']
assert sha(x['preservation_manifest'])==x['preservation_sha256']
for pins in (x['operation_hashes'],json.loads(Path(x['preservation_manifest']).read_text())):
 for name,digest in pins.items():assert sha(name)==digest,name
files=[preservation_path,semantic_path,g/'guard-status.json',g/'host-memory-samples.jsonl',g/'runner.log']+list(c.glob('phase-*.json'))
if 'recovery' in x:
 files += [Path(p) for p in x.get('extra_evidence',[str(c/'amendment.json'),str(c/'failed-state-validation.json'),str(c/'failed-blocker-state.json')])]
 files += [Path(p) for p in x['resolved_failures']]
 for name,digest in x['resolved_failures'].items():assert sha(name)==digest,name
for folder in (b/'acceptance-v1',selected):
 files += [p for p in folder.glob('*.json') if p.is_file()]
 files += [p for stage in ('initial','final') for p in (folder/('evaluation-'+stage)).glob('*.json') if p.is_file()]
evidence={str(p.relative_to(b)):dict(sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode()) for p in files}
all_artifacts={str(p.relative_to(b)):sha(p) for folder in (b/'acceptance-v1',selected) for p in folder.rglob('*') if p.is_file()}
samples=[json.loads(s) for s in (g/'host-memory-samples.jsonl').read_text().splitlines()]
print(json.dumps(dict(files=evidence,audit=dict(status='passed',preserved_files=audit['after_files'],artifacts=all_artifacts,min_available_gib=min(s['available_memory_bytes'] for s in samples)/2**30,guard=guard))))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'start', 'status', 'fetch'))
    args = parser.parse_args()
    if args.action == 'stage':
        overlays = ('src/patchwork_automaton/baselines/hartford.py',
                    'examples/verify_hartford_imitation.py',
                    'tests/test_hartford_baselines.py',
                    'tests/test_hartford_imitation_verification.py')
        payload = dict(old=json.loads((OLD/'launch.json').read_text()),
                       entropy=json.loads((ENTROPY/'launch.json').read_text()),
                       base=BASE, policy_sha256=POLICY_SHA,
                       overlays={name:base64.b64encode((REPO/name).read_bytes()).decode() for name in overlays},
                       operations={name:base64.b64encode((HERE/name).read_bytes()).decode()
                                   for name in ('run_verification.py','audit_results.py','protocol.md')})
        result = remote(STAGE, payload, 1800)
        with (HERE/'launch.json').open('x') as stream:
            json.dump(result, stream, indent=2, sort_keys=True); stream.write('\n')
        print(json.dumps({k:result[k] for k in ('status','output','preserved_files')},indent=2))
        return
    launch = json.loads((HERE/'launch.json').read_text())
    result = remote({'start':START,'status':STATUS,'fetch':FETCH}[args.action], launch, 1800)
    if args.action == 'fetch':
        for name, row in result['files'].items():
            path = HERE/'evidence'/name; path.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(row['data'])
            assert hashlib.sha256(data).hexdigest() == row['sha256']
            if path.exists(): assert path.read_bytes() == data
            else:
                with path.open('xb') as stream: stream.write(data)
        result['audit']['fetched_files'] = {k:v['sha256'] for k,v in result['files'].items()}
        path=HERE/'audit.json';data=json.dumps(result['audit'],indent=2,sort_keys=True)+'\n'
        if path.exists(): assert path.read_text()==data
        else:
            with path.open('x') as stream:stream.write(data)
        print(json.dumps({k:result['audit'][k] for k in ('status','preserved_files','min_available_gib')},indent=2))
        return
    path = HERE/('start-receipt.json' if args.action=='start' else 'latest-status.json')
    if path.exists():
        archive=HERE/'monitor-history'; archive.mkdir(exist_ok=True)
        import time
        (archive/(str(time.time_ns())+'-'+path.name)).write_bytes(path.read_bytes())
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
