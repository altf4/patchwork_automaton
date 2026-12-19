"""Stage, start once, and observe the authorized offline entropy diagnostic."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'hartford-identity-adam-ab-2026-11-05'
BASE = '/home/altf4/benchmarks/hartford-entropy-diagnostic-20261106'


def remote(code, payload, timeout=180):
    old = json.loads((OLD/'launch.json').read_text())
    r = old['remote']
    shell = 'source '+shlex.quote(r['environment_source'])+'\nexec '+shlex.join(['python3','-c',code])
    result = subprocess.run(r['ssh_argv_prefix']+[shlex.join(['/bin/bash','-c',shell])],
                            input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr+'\n'+result.stdout)
    return json.loads(result.stdout)


STAGE = r'''
import base64, fcntl, hashlib, json, shlex, shutil, sys
from pathlib import Path
p=json.load(sys.stdin); old=p['old']; base=Path(p['base'])
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
    with Path(path).open('x') as f: json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
assert not base.exists(), 'Diagnostic base already exists'
guard=json.loads((Path(old['guard'])/'guard-status.json').read_text())
assert guard['guard_exit_code']==0 and guard['child_exit_code']==0
assert shutil.disk_usage(base.parent).free>=32*2**30
for arm in ('inherited','fresh'):
    assert (Path(old['arms'][arm]['output'])/'run.lock').is_file()
pins={str(Path(old['project'])/k):v for k,v in old['source_hashes'].items()}
pins.update(old['engine_files']);pins.update(old['preserved_files'])
for name,digest in pins.items():
    assert sha(name)==digest, name
# Complete immutable prior experiment, including retained training and all evaluations.
preserved={str(path):sha(path) for path in sorted(Path(old['output']).rglob('*')) if path.is_file()}
preserved.update(pins)
base.mkdir();(base/'ops').mkdir();(base/'launch-v1').mkdir()
for name,data in p['files'].items():
    with (base/'ops'/name).open('xb') as f:f.write(base64.b64decode(data))
manifest=base/'prior-experiment-preservation.json';write(manifest,preserved)
protected=dict(pins)
protected[str(Path(old['arms']['inherited']['output'])/'report.json')]=preserved[str(Path(old['arms']['inherited']['output'])/'report.json')]
for path in (base/'ops').iterdir():protected[str(path)]=sha(path)
spec=dict(schema=1,original_output=old['arms']['inherited']['output'],datasets=[dict(round=9,checkpoint_round=8),dict(round=10,checkpoint_round=9)],protected_files=protected,operation_seed=672611060,bootstrap_seed=682611060,bootstrap_resamples=4000)
write(base/'spec.json',spec)
python=old['remote']['venv_python'];project=old['project']
launch=dict(schema=1,status='prepared',output=str(base),project=project,remote=old['remote'],environment=old['environment'],original_launch_sha256=p['original_launch_sha256'],original_output=old['output'],preservation_manifest=str(manifest),preservation_sha256=sha(manifest),preserved_files=len(preserved),read_locks=[str(Path(old['arms'][arm]['output'])/'run.lock') for arm in ('inherited','fresh')],probe_command=[python,'-u',str(base/'ops/probe.py'),'--spec',str(base/'spec.json'),'--output',str(base/'results-v1')],guard=str(base/'guard-v1'),session='hartford-entropy-diagnostic-20261106',launcher=str(base/'launch-v1/launcher.sh'),remote_launch=str(base/'launch.json'),new_games=0,production_updates=0)
command=[python,'-u',str(base/'ops/run_diagnostic.py'),'--launch',str(base/'launch.json')]
write(base/'launch-v1/command.json',command)
argv=[python,'-u',str(Path(project)/'scripts/guard-hartford-run.py'),'--root',launch['guard'],'--command',str(base/'launch-v1/command.json'),'--cwd',project,'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
launch['guard_command']=argv
script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\n'
script+='export '+shlex.join([k+'='+str(v) for k,v in old['environment'].items()])+'\n'
script+='exec '+shlex.join(argv)+' > '+shlex.quote(str(base/'launch-v1/supervisor.log'))+' 2>&1\n'
with Path(launch['launcher']).open('x') as f:f.write(script)
launch['operation_hashes']={str(path):sha(path) for path in list((base/'ops').iterdir())+[base/'spec.json',base/'launch-v1/command.json',Path(launch['launcher'])]}
write(base/'launch.json',launch)
print(json.dumps(launch))
'''

START = r'''
import fcntl,hashlib,json,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
x=json.load(sys.stdin);base=Path(x['output'])
with (base/'admission.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads(Path(x['remote_launch']).read_text())==x
    assert not Path(x['guard']).exists() and not (base/'start-receipt.json').exists()
    assert shutil.disk_usage(base).free>=32*2**30
    available=next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    assert available>=3*1024**2
    for name,digest in x['operation_hashes'].items():
        with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=path.read_bytes().decode(errors='replace').split(chr(0))
        except OSError:continue
        assert not any(a=='examples.train_hartford_ppo' or a.endswith(('/probe.py','/run_diagnostic.py','/evaluate.py','/run_suite.py','/redo_suite.py')) for a in args[1:]),'Owned task still active: '+str(path)
    subprocess.run(['tmux','new-session','-d','-s',x['session'],shlex.join(['/bin/bash',x['launcher']])],check=True)
    receipt=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),session=x['session'])
    with (base/'start-receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))
'''

STATUS = r'''
import json,shutil,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard'])
def read(p):return json.loads(p.read_text()) if p.exists() else None
log=g/'runner.log'
print(json.dumps(dict(guard=read(g/'guard-status.json'),failure=read(b/'failure.json'),preservation_audit=read(b/'preservation-audit.json'),memory=[s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','MemTotal:'))],disk_free_gib=shutil.disk_usage(b).free/2**30,log_tail=log.read_text(errors='replace')[-16000:] if log.exists() else '',results=[str(p.relative_to(b)) for p in (b/'results-v1').rglob('*.json')])))
'''

FETCH = r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard'])
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
guard=json.loads((g/'guard-status.json').read_text())
assert guard['status']=='exited' and guard['guard_exit_code']==0 and guard['child_exit_code']==0
assert guard['reason']=='child_exit' and guard['limits']['min_available_mib']==1536 and guard['limits']['memory_grace_seconds']==5
assert not (b/'failure.json').exists()
audit=json.loads((b/'preservation-audit.json').read_text());assert audit['status']=='passed' and audit['original_experiment_unchanged']
assert sha(x['preservation_manifest'])==x['preservation_sha256']
for pins in (x['operation_hashes'],json.loads(Path(x['preservation_manifest']).read_text()),json.loads((b/'results-v1/input-hashes.json').read_text())):
    for name,digest in pins.items():assert sha(name)==digest,name
result=json.loads((b/'results-v1/result.json').read_text())
assert result['passed'] and result['new_games']==0 and result['production_updates']==0 and result['disposable_ppo_updates']==4
files=[b/'preservation-audit.json',b/'spec.json',g/'guard-status.json',g/'host-memory-samples.jsonl',g/'runner.log',b/'launch-v1/supervisor.log']
files += [p for p in (b/'results-v1').rglob('*') if p.is_file() and 'checkpoints' not in p.parts]
checkpoints={str(p):sha(p) for p in (b/'results-v1').rglob('*') if p.is_file() and 'checkpoints' in p.parts}
samples=[json.loads(s) for s in (g/'host-memory-samples.jsonl').read_text().splitlines()]
summary=dict(status='passed',verified_preservation_files=audit['after_files'],checkpoint_hashes=checkpoints,min_available_gib=min(s['available_memory_bytes'] for s in samples)/2**30,guard=guard)
print(json.dumps(dict(audit=summary,files={str(p.relative_to(b)):dict(sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode()) for p in files})))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('stage','start','status','fetch'))
    a=p.parse_args()
    if a.action=='stage':
        old=json.loads((OLD/'launch.json').read_text())
        assert json.loads((OLD/'completion.json').read_text())['status']=='complete'
        files={n:base64.b64encode((HERE/n).read_bytes()).decode() for n in ('probe.py','run_diagnostic.py','report.py','protocol.md')}
        x=remote(STAGE,dict(old=old,base=BASE,files=files,original_launch_sha256=hashlib.sha256((OLD/'launch.json').read_bytes()).hexdigest()),1800)
        with (HERE/'launch.json').open('x') as f:json.dump(x,f,indent=2,sort_keys=True);f.write('\n')
        print(json.dumps({k:x[k] for k in ('status','output','preserved_files')},indent=2))
    else:
        x=json.loads((HERE/'launch.json').read_text())
        if a.action=='fetch':
            y=remote(FETCH,x,1800)
            for name,value in y['files'].items():
                path=HERE/'evidence'/name
                path.parent.mkdir(parents=True,exist_ok=True)
                data=base64.b64decode(value['data'])
                assert hashlib.sha256(data).hexdigest()==value['sha256']
                if path.exists():assert path.read_bytes()==data
                else:
                    with path.open('xb') as f:f.write(data)
            y['audit']['fetched_files']={name:value['sha256'] for name,value in y['files'].items()}
            path=HERE/'audit.json';data=json.dumps(y['audit'],indent=2,sort_keys=True)+'\n'
            if path.exists():assert path.read_text()==data
            else:
                with path.open('x') as f:f.write(data)
            print(json.dumps({k:y['audit'][k] for k in ('status','verified_preservation_files','min_available_gib')},indent=2))
            return
        y=remote(START if a.action=='start' else STATUS,x)
        target=HERE/('start-receipt.json' if a.action=='start' else 'latest-status.json')
        target.write_text(json.dumps(y,indent=2)+'\n')
        print(json.dumps(y,indent=2))


if __name__=='__main__':main()
