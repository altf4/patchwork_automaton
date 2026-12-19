"""Freeze, run once, observe, and fetch the authorized offline diagnostic."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'hartford-imitation-verification-2026-11-06'
ENTROPY = HERE.parent / 'hartford-entropy-diagnostic-2026-11-06'
BASE = '/home/altf4/benchmarks/hartford-learning-signal-diagnostic-20261106'


def remote(code, payload, timeout=180):
    route = payload.get('remote') or payload.get('old', {}).get('remote')
    if route is None:
        raise ValueError('An authoritative SSH route is required')
    command = 'source ' + shlex.quote(route['environment_source']) + '\nexec ' + shlex.join(['python3', '-c', code])
    result = subprocess.run(route['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-c', command])],
                            input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr + '\n' + result.stdout)
    return json.loads(result.stdout)


STAGE = r'''
import base64,fcntl,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['old'];base=Path(p['base']);locks=[]
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
assert not base.exists(),'Diagnostic already staged'
guard=json.loads((Path(old['guard'])/'guard-status.json').read_text())
assert guard['status']=='exited' and guard['guard_exit_code']==guard['child_exit_code']==0
assert shutil.disk_usage(base.parent).free>=32*2**30
read_locks=old['read_locks']+[str(Path(old['output'])/'run.lock')]
try:
 for name in read_locks:
  f=open(name,'r');fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);locks.append(f)
 assert sha(old['preservation_manifest'])==old['preservation_sha256']
 pins=json.loads(Path(old['preservation_manifest']).read_text());pins.update(old['operation_hashes'])
 for name,digest in pins.items():assert sha(name)==digest,name
 for original in (Path(old['output']),Path(p['entropy']['output'])):
  pins.update({str(f):sha(f) for f in original.rglob('*') if f.is_file()})
 dataset=Path(old['results_directory'])/'dataset.json';data=json.loads(dataset.read_text())
 rows=[r for r in data['games'] if r['index']%5 in (0,4)]
 assert len(rows)==800
 assert sum(r['samples'] for r in rows if r['index']%5==0)==136725
 assert sum(r['samples'] for r in rows if r['index']%5==4)==130925
 parent=Path(old['parent_checkpoint']);assert sha(parent/'policy.keras')==old['parent_policy_sha256']
 base.mkdir();(base/'ops').mkdir();(base/'launch-v1').mkdir()
 for name,body in p['files'].items():
  with (base/'ops'/name).open('xb') as f:f.write(base64.b64decode(body))
 manifest=base/'prior-experiment-preservation.json';write(manifest,pins)
 protected={str(f):sha(f) for f in parent.iterdir() if f.is_file()}
 protected[str(dataset)]=sha(dataset)
 protected.update({r['records_path']:r['records_sha256'] for r in rows})
 protected.update(old['source_hashes']);protected.update(old['engine_files'])
 protected.update({str(f):sha(f) for f in (base/'ops').iterdir()})
 companion=json.loads((base/'ops/existing-rl-analysis.json').read_text())
 assert companion['source_sha256']==sha(Path(p['entropy']['output'])/'results-v1/result.json')
 assert companion['analysis_source_sha256']==sha(base/'ops/existing_rl_analysis.py')
 spec=dict(schema=1,parent_checkpoint=str(parent),parent_policy_sha256=old['parent_policy_sha256'],teacher_dataset=str(dataset),protected_files=protected,bootstrap_seed=792611060000,bootstrap_resamples=4000,new_games=0,production_updates=0)
 write(base/'spec.json',spec)
 env=dict(old['environment']);env['PYTHONPATH']=env['PYTHONPATH']+':'+str(base/'ops')
 python=old['remote']['venv_python'];project=old['project'];output=base/'results-v1'
 common=[python,'-u',str(base/'ops/probe.py'),'--spec',str(base/'spec.json'),'--output',str(output)]
 phases=[dict(name='focused-tests',command=[python,'-m','unittest','discover','-s',str(base/'ops'),'-p','test_probe.py'],timeout_seconds=600)]
 for phase in ('prepare','parity'):
  phases.append(dict(name=phase,command=common+['--phase',phase],timeout_seconds=1800))
 for branch in ('ce','ratio_unclipped','ratio_clipped','ratio_clipped_guarded','ratio_clipped_guarded_entropy'):
  phases.append(dict(name=branch,command=common+['--phase','branch','--branch',branch],timeout_seconds=1800))
 phases.append(dict(name='assemble',command=common+['--phase','assemble'],timeout_seconds=1800))
 launch=dict(schema=1,status='prepared',output=str(base),project=project,remote=old['remote'],environment=env,engine_files=old['engine_files'],original_launch_sha256=p['original_launch_sha256'],parent_checkpoint=str(parent),parent_policy_sha256=old['parent_policy_sha256'],teacher_dataset=str(dataset),preservation_manifest=str(manifest),preservation_sha256=sha(manifest),preserved_files=len(pins),read_locks=read_locks,phases=phases,guard=str(base/'guard-v1'),session='hartford-learning-signal-diagnostic-20261106',launcher=str(base/'launch-v1/launcher.sh'),remote_launch=str(base/'launch.json'),new_games=0,production_updates=0)
 write(base/'launch-v1/command.json',[python,'-u',str(base/'ops/run_diagnostic.py'),'--launch',launch['remote_launch']])
 argv=[python,'-u',str(Path(project)/'scripts/guard-hartford-run.py'),'--root',launch['guard'],'--command',str(base/'launch-v1/command.json'),'--cwd',project,'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
 launch['guard_command']=argv
 script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(argv)+' > '+shlex.quote(str(base/'launch-v1/supervisor.log'))+' 2>&1\n'
 with Path(launch['launcher']).open('x') as f:f.write(script)
 launch['operation_hashes']={str(f):sha(f) for f in list((base/'ops').iterdir())+[base/'spec.json',base/'launch-v1/command.json',Path(launch['launcher'])]}
 write(base/'launch.json',launch)
 print(json.dumps(launch))
finally:
 for f in locks:f.close()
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
 available=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
 assert available>=3*1024**2
 for name,digest in x['operation_hashes'].items():
  with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=path.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(v=='examples.train_hartford_ppo' or v.endswith(('/probe.py','/run_diagnostic.py','/verify_hartford_imitation.py','/recovery_run.py','/evaluate.py','/run_suite.py','/redo_suite.py')) for v in a[1:]),str(path)
 subprocess.run(['tmux','new-session','-d','-s',x['session'],shlex.join(['/bin/bash',x['launcher']])],check=True)
 result=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),session=x['session'])
 with (base/'start-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
'''

STATUS = r'''
import json,shutil,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard'])
def read(p):return json.loads(p.read_text()) if p.exists() else None
log=g/'runner.log'
print(json.dumps(dict(guard=read(g/'guard-status.json'),failure=read(b/'failure.json'),preservation_audit=read(b/'preservation-audit.json'),memory=[s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','MemTotal:'))],disk_free_gib=shutil.disk_usage(b).free/2**30,log_tail=log.read_text(errors='replace')[-16000:] if log.exists() else '',completed_phases=[read(p) for p in sorted((b/'launch-v1').glob('phase-*.json'))],results=[str(p.relative_to(b)) for p in (b/'results-v1').rglob('*.json')])))
'''

FETCH = r'''
import base64,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);b=Path(x['output']);g=Path(x['guard']);out=b/'results-v1'
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
guard=json.loads((g/'guard-status.json').read_text())
assert guard['status']=='exited' and guard['guard_exit_code']==guard['child_exit_code']==0
assert guard['limits']['min_available_mib']==1536 and guard['limits']['memory_grace_seconds']==5
assert not (b/'failure.json').exists() and not list(out.rglob('*failure.json'))
assert len(list((b/'launch-v1').glob('phase-*.json')))==len(x['phases'])
preserved=json.loads((b/'preservation-audit.json').read_text());assert preserved['status']=='passed' and preserved['original_experiment_unchanged']
assert sha(x['preservation_manifest'])==x['preservation_sha256']
for pins in (x['operation_hashes'],json.loads(Path(x['preservation_manifest']).read_text()),json.loads((out/'input-hashes.json').read_text())):
 for name,digest in pins.items():assert sha(name)==digest,name
result=json.loads((out/'result.json').read_text())
assert result['passed'] and result['new_games']==result['production_updates']==0
assert sha(out/'result.json')==preserved['result_sha256']
expected={'ce','ratio_unclipped','ratio_clipped','ratio_clipped_guarded','ratio_clipped_guarded_entropy'}
assert set(result['branches'])==expected and result['parity']['passed']
assert result['preparation']['splits']['training']['games']==400 and result['preparation']['splits']['validation']['games']==400
assert result['preparation']['splits']['training']['choices']==136725 and result['preparation']['splits']['validation']['choices']==130925
for name,digest in result['artifact_hashes'].items():assert sha(out/name)==digest,name
initial=result['parity']['initial_proof']
for name,row in result['branches'].items():
 assert row['passed'] and row['critic_exact'] and row['epochs_requested']==2 and row['batch_size']==512
 assert row['final_actor_iterations']==initial['actor_iterations']+row['accepted_steps']
 assert row['final_critic_iterations']==initial['critic_iterations']
 for key in ('model_sha256','actor_adam_sha256','critic_adam_sha256','rng_state','actor_iterations','critic_iterations'):
  assert row['initial_proof'][key]==initial[key],(name,key)
 for path,digest in row['final_artifacts'].items():assert sha(path)==digest,path
files=[b/'preservation-audit.json',b/'spec.json',g/'guard-status.json',g/'host-memory-samples.jsonl',g/'runner.log']+list((b/'launch-v1').glob('phase-*.json'))
files += [p for p in out.rglob('*.json') if 'checkpoints' not in p.parts]
artifacts={str(p.relative_to(b)):sha(p) for p in out.rglob('*') if p.is_file()}
samples=[json.loads(s) for s in (g/'host-memory-samples.jsonl').read_text().splitlines()]
audit=dict(status='passed',preserved_files=preserved['after_files'],artifacts=artifacts,guard=guard,min_available_gib=min(s['available_memory_bytes'] for s in samples)/2**30)
print(json.dumps(dict(audit=audit,files={str(p.relative_to(b)):dict(sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode()) for p in files})))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('stage', 'start', 'status', 'fetch'))
    args = parser.parse_args()
    if args.action == 'stage':
        old = json.loads((OLD / 'launch.json').read_text())
        assert json.loads((OLD / 'completion.json').read_text())['status'] == 'complete'
        names = ('probe.py', 'test_probe.py', 'run_diagnostic.py', 'protocol.md',
                 'report.py', 'existing_rl_analysis.py', 'test_existing_rl_analysis.py',
                 'existing-rl-analysis.json')
        payload = dict(old=old, entropy=json.loads((ENTROPY / 'launch.json').read_text()), base=BASE,
                       original_launch_sha256=hashlib.sha256((OLD / 'launch.json').read_bytes()).hexdigest(),
                       files={n: base64.b64encode((HERE / n).read_bytes()).decode() for n in names})
        launch = remote(STAGE, payload, 1800)
        with (HERE / 'launch.json').open('x') as stream:
            json.dump(launch, stream, indent=2, sort_keys=True)
            stream.write('\n')
        print(json.dumps({k: launch[k] for k in ('status', 'output', 'preserved_files')}, indent=2))
        return
    launch = json.loads((HERE / 'launch.json').read_text())
    result = remote({'start': START, 'status': STATUS, 'fetch': FETCH}[args.action], launch, 1800)
    if args.action == 'fetch':
        for name, value in result['files'].items():
            path = HERE / 'evidence' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(value['data'])
            assert hashlib.sha256(data).hexdigest() == value['sha256']
            if path.exists():
                assert path.read_bytes() == data
            else:
                with path.open('xb') as stream:
                    stream.write(data)
        result['audit']['fetched_files'] = {n: v['sha256'] for n, v in result['files'].items()}
        path = HERE / 'audit.json'
        data = json.dumps(result['audit'], indent=2, sort_keys=True) + '\n'
        if path.exists():
            assert path.read_text() == data
        else:
            with path.open('x') as stream:
                stream.write(data)
        print(json.dumps({k: result['audit'][k] for k in ('status', 'preserved_files', 'min_available_gib')}, indent=2))
        return
    path = HERE / ('start-receipt.json' if args.action == 'start' else 'latest-status.json')
    if path.exists():
        import time
        archive = HERE / 'monitor-history'
        archive.mkdir(exist_ok=True)
        with (archive / (str(time.time_ns()) + '-' + path.name)).open('xb') as stream:
            stream.write(path.read_bytes())
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
