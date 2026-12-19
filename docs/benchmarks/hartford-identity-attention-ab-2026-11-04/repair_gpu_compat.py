"""Stage a recorded preproduction GPU-kernel compatibility repair; never launch.

The failed acceptance collected no games. This moves only current source pins
and future guard/control paths; all prepared checkpoint and optimizer/RNG bytes
remain untouched. A separate strict-GPU smoke and fresh guarded acceptance are
required before production may start.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OVERLAYS = {
    'src/patchwork_automaton/neural/compact_attention_model.py': ROOT / 'src/patchwork_automaton/neural/compact_attention_model.py',
    'tests/test_compact_attention.py': ROOT / 'tests/test_compact_attention.py',
    **{'scripts/hartford-attention/' + name: HERE / name
       for name in ('acceptance.py', 'manage.py', 'monitor.py')},
}

REMOTE = r'''
import base64,copy,fcntl,hashlib,json,os,shlex,shutil,subprocess,sys
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
s=json.load(sys.stdin);old=s['launch'];base=Path(old['output']);old_project=Path(old['project'])
project=base/'project-v2';archive=base/'gpu-compatibility-recovery-v1'
remote_launch=Path(old['remote_launch'])
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 with tmp.open('w') as f:f.write(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
 tmp.replace(p)
 fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def file_map(root):
 return {str(p):sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file() and '.local' not in p.relative_to(root).parts}
def check_pins(pins):
 for p,h in pins.items():
  if sha(p)!=h:raise ValueError('Preserved artifact changed: '+p)
def no_owned_processes():
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   pid=int(path.parent.name)
   if pid==os.getpid():continue
   args=path.read_bytes().split(b'\0')
   if b'examples.train_hartford_ppo' in args:raise RuntimeError('Owned learner remains active')
   if any(a.startswith(str(base).encode()+b'/') and a.endswith(b'.py') for a in args):
    raise RuntimeError('Experiment process remains active: '+str(pid))
   env=(path.parent/'environ').read_bytes().split(b'\0')
   if any(e.startswith(b'PYTHONPATH=') and str(old_project).encode() in e for e in env):
    # Includes spawned inference workers whose command line omits the project.
    if args and args[0] and 'Z' not in (path.parent/'stat').read_text().split(') ',1)[1].split()[0]:
     raise RuntimeError('Experiment environment still active: '+str(pid))
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
if old_project.name!='project-v1' or read(remote_launch)!=old:
 raise ValueError('Authoritative launch changed or repair was already adopted')
if old.get('status')!='prepared' or old.get('source_amendments'):
 raise ValueError('Repair is limited to the original prepared experiment')
if project.exists() or archive.exists():raise FileExistsError('Repair evidence exists; inspect it rather than repeat adoption')
allowed={'src/patchwork_automaton/neural/compact_attention_model.py','tests/test_compact_attention.py',
 'scripts/hartford-attention/acceptance.py','scripts/hartford-attention/manage.py','scripts/hartford-attention/monitor.py'}
if set(s['overlays'])!=allowed:raise ValueError('Unexpected repair overlay')
old_acceptance=Path(old.get('acceptance_output',str(base/'acceptance-v1')))
old_accept_guard=Path(old.get('acceptance_guard',str(base/'acceptance-guard-v1')))
old_accept_control=Path(old.get('acceptance_control',str(base/'acceptance-launch-v1')))
status=read(old_accept_guard/'guard-status.json')
if status.get('guard_exit_code')!=1 or status.get('status') not in ('exited','stopped'):
 raise ValueError('Expected original failed acceptance guard exit 1')
if not old_acceptance.is_dir():raise ValueError('Original failed acceptance evidence is missing')
logs='\n'.join(p.read_text(errors='replace') for p in old_accept_guard.rglob('*.log'))
if 'RaggedTensorToVariant' not in logs or not ('GPU:0' in logs or 'GPU' in logs) or not ('kernel' in logs or 'Could not satisfy' in logs):
 raise ValueError('Original acceptance failure is not the diagnosed strict-GPU kernel incompatibility')
if (old_acceptance/'result.json').exists() or list(old_acceptance.rglob('game-*.json')) or list(old_acceptance.rglob('*.pkl.gz')):
 raise ValueError('Acceptance contains games/results; zero-game amendment is inapplicable')
if list(old_acceptance.rglob('schedule.json')) or list(old_acceptance.rglob('game-*.json.gz')):
 raise ValueError('Acceptance reached scheduled gameplay')
probe=base/'gpu-compatibility-probe-v2';gpu=read(probe/'result.json')
model_digest=hashlib.sha256(base64.b64decode(s['overlays']['src/patchwork_automaton/neural/compact_attention_model.py'])).hexdigest()
if (gpu.get('passed') is not True or gpu.get('strict_gpu_placement') is not True
    or gpu.get('finite_gradients') is not True or gpu.get('gradient_arrays')!=75
    or gpu.get('production_updates')!=0 or gpu.get('games')!=0 or gpu.get('source_sha256')!=model_digest):
 raise ValueError('Strict-GPU probe did not pass against the exact repair source')
regression_log=base64.b64decode(s['regression_log'])
if b'Ran 10 tests' not in regression_log or b'\nOK' not in regression_log:
 raise ValueError('Ten focused compatibility regression tests have not passed')
if (base/'start-receipt.json').exists() or Path(old['guard']).exists():
 raise ValueError('Production was already attempted')
no_owned_processes()
with ExitStack() as locks:
 for p in [base/'launch-admission.lock',base/'orchestrator.lock',*[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
  f=locks.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 no_owned_processes()
 original_launch_bytes=remote_launch.read_bytes()
 preserved=dict(old['preserved_files']);preserved.update(old['engine_files'])
 old_source={str(old_project/name):h for name,h in old['source_hashes'].items()}
 check_pins(preserved);check_pins(old_source)
 immutable={};manifests={};reports={}
 for name,arm in old['arms'].items():
  root=Path(arm['output']);report=read(root/'report.json');manifest=read(root/'manifest.json')
  if (report.get('status')!='prepared' or report.get('completed_games')!=0 or report.get('rounds')
      or report.get('evaluations') or set(report.get('checkpoints',{}))!={'0'}):
   raise ValueError('Arm is not untouched prepared checkpoint zero: '+name)
  if report['config']!=arm['config'] or manifest['config']!=arm['config']:
   raise ValueError('Prepared configuration changed: '+name)
  if sorted(p.name for p in (root/'checkpoints').glob('round-*'))!=['round-0000']:
   raise ValueError('Arm already has a later or temporary checkpoint')
  if (root/'rollouts').exists() and any((root/'rollouts').iterdir()):raise ValueError('Arm has production collection artifacts')
  for fn,h in arm['initial_checkpoint_hashes'].items():immutable[str(root/'checkpoints/round-0000'/fn)]=h
  immutable[str(root/'report.json')]=sha(root/'report.json')
  immutable[str(root/'checkpoints/latest.json')]=sha(root/'checkpoints/latest.json')
  immutable[str(root/'fork-provenance.json')]=sha(root/'fork-provenance.json')
  if (root/'attention-transfer.json').exists():immutable[str(root/'attention-transfer.json')]=sha(root/'attention-transfer.json')
  manifests[name]=manifest;reports[name]=report
 check_pins(immutable)
 archive.mkdir()
 # Keep original bytes and directory trees before creating the replacement.
 (archive/'launch-before.json').write_bytes(original_launch_bytes)
 (archive/'repair_gpu_compat.py').write_bytes(base64.b64decode(s['repair_script']))
 (archive/'gpu-compatibility-regression.log').write_bytes(regression_log)
 for name in ('gpu-compatibility-probe-v1','gpu-compatibility-probe-v2'):
  if (base/name).exists():shutil.copytree(base/name,archive/name,symlinks=True)
 for label,path in [('acceptance-v1',old_acceptance),('acceptance-guard-v1',old_accept_guard),
                    ('acceptance-control-v1',old_accept_control),('production-control-v1',Path(old['control']))]:
  if path.exists():shutil.copytree(path,archive/label,symlinks=True)
 for fn in ('accept-receipt.json','suite-progress.json','monitor-state.json'):
  if (base/fn).is_file():shutil.copy2(base/fn,archive/fn)
 for name,arm in old['arms'].items():
  folder=archive/name;folder.mkdir();root=Path(arm['output'])
  for fn in ('manifest.json','report.json','fork-provenance.json','attention-transfer.json'):
   if (root/fn).is_file():shutil.copy2(root/fn,folder/fn)
  shutil.copytree(root/'checkpoints/round-0000',folder/'checkpoint-zero')
  shutil.copy2(root/'checkpoints/latest.json',folder/'latest.json')
 write(archive/'original-source-hashes.json',old['source_hashes'])
 write(archive/'immutable-production-hashes.json',immutable)
 write(archive/'preproduction-observation.json',dict(guard=status,acceptance_games=0,
       control_games=0,attention_games=0,owned_processes=0,observed_at=datetime.now(timezone.utc).isoformat()))
 shutil.copytree(old_project,project,symlinks=True,ignore=shutil.ignore_patterns('.local','__pycache__'))
 (project/'.local').mkdir()
 for p in (old_project/'.local').iterdir():
  if not p.is_symlink():raise ValueError('Unexpected non-symlink shared native dependency')
  (project/'.local'/p.name).symlink_to(os.readlink(p),target_is_directory=p.is_dir())
 for name,encoded in s['overlays'].items():
  target=project/name;target.unlink();target.write_bytes(base64.b64decode(encoded))
 source_hashes={str(p.relative_to(project)):sha(p) for p in sorted(project.rglob('*'))
                if p.is_file() and '.local' not in p.relative_to(project).parts}
 changed={p for p in old['source_hashes'].keys()|source_hashes.keys() if old['source_hashes'].get(p)!=source_hashes.get(p)}
 if not changed<=allowed or 'src/patchwork_automaton/neural/compact_attention_model.py' not in changed:
  raise ValueError('Unexpected source changes in execution-only repair: '+str(sorted(changed)))
 env=dict(old['environment']);env['PYTHONPATH']=f'{project}/src:{project}/tests:{project}'
 check_code="""import json,sys;from pathlib import Path
from examples.train_hartford_ppo import source_manifest,hartford_preflight,require_hartford_ready
from patchwork_automaton.neural.devices import configure_runtime
configure_runtime('cpu',hide_gpu=True)
from patchwork_automaton.rl.hartford_attention import audit_transfer
s=json.load(sys.stdin);ready=hartford_preflight(playback='direct');require_hartford_ready(ready)
audits={n:audit_transfer(Path(a['output'])/'checkpoints/round-0000',a['config']) for n,a in s['arms'].items()}
print(json.dumps(dict(source=source_manifest(),readiness=ready,initial_transfer_audits=audits)))
"""
 check=subprocess.run([old['remote']['venv_python'],'-c',check_code],input=json.dumps(dict(arms=old['arms'])),
  cwd=project,env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')),
  text=True,capture_output=True,timeout=180)
 (archive/'cpu-validation-stdout.log').write_text(check.stdout);(archive/'cpu-validation-stderr.log').write_text(check.stderr)
 if check.returncode:raise RuntimeError('New-source read-only validation failed: '+check.stderr)
 checked=json.loads(check.stdout)
 for name in old['arms']:
  if checked['readiness']!=manifests[name]['pins']['readiness']:
   raise ValueError('Preflight readiness or engine changed')
  if checked['initial_transfer_audits'][name]!=old['arms'][name]['initial_transfer_audit']:
   raise ValueError('Prepared checkpoint transfer proof changed on new execution source')
  source_changes={p for p in checked['source'].keys()|manifests[name]['pins']['source'].keys()
                  if checked['source'].get(p)!=manifests[name]['pins']['source'].get(p)}
  if source_changes!={'src/patchwork_automaton/neural/compact_attention_model.py'}:
   raise ValueError('Training-source amendment is not limited to attention execution')
 check_pins(immutable);check_pins(old_source)
 record=copy.deepcopy(old);guard=base/'run-gpu-compat-v2-guard';control=base/'run-gpu-compat-v2-launch'
 for path in (guard,control,base/'acceptance-v2',base/'acceptance-guard-v2',base/'acceptance-launch-v2'):
  if path.exists():raise FileExistsError('Fresh control/guard/acceptance path already exists: '+str(path))
 control.mkdir()
 record.update(project=str(project),source_hashes=source_hashes,environment=env,guard=str(guard),control=str(control),
  acceptance_output=str(base/'acceptance-v2'),acceptance_guard=str(base/'acceptance-guard-v2'),
  acceptance_control=str(base/'acceptance-launch-v2'),status='prepared')
 record['remote']=dict(record['remote'],working_directory=str(project),environment_overrides=env)
 record['source_overlay_sha256']=dict(record.get('source_overlay_sha256',{}),**{n:source_hashes[n] for n in allowed})
 for arm in record['arms'].values():arm['command']=[x.replace(str(old_project)+'/',str(project)+'/') for x in arm['command']]
 for panel in record['evaluations'].values():
  panel['script']=panel['script'].replace(str(old_project)+'/',str(project)+'/');panel['guard']=str(guard)
 record['evaluation']=record['evaluations']['head-to-head']
 command=[old['remote']['venv_python'],'-u',str(project/'scripts/hartford-attention/run_suite.py'),'--launch',str(remote_launch)]
 supervised=list(old['supervisor_argv'])
 supervised=[x.replace(str(old_project)+'/',str(project)+'/') for x in supervised]
 for flag,value in [('--root',guard),('--command',control/'command.json'),('--cwd',project)]:
  supervised[supervised.index(flag)+1]=str(value)
 write(control/'command.json',command)
 shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(record['remote']['environment_source'])]
 shell+=['export '+k+'='+shlex.quote(v) for k,v in env.items()]
 shell+=['cd '+shlex.quote(str(project)),'exec '+shlex.join(supervised)]
 launcher=control/'launch.sh';launcher.write_text('\n'.join(shell)+'\n')
 subprocess.run(['/bin/bash','-n',str(launcher)],check=True)
 record.update(launcher=str(launcher),supervisor_argv=supervised,command_argv=command)
 new_manifests={name:dict(value,pins=dict(value['pins'],source=checked['source'])) for name,value in manifests.items()}
 for name,value in new_manifests.items():write(archive/(name+'-manifest-after.json'),value)
 amendment=dict(schema=1,name='gpu-compatibility-recovery-v1',created_at=datetime.now(timezone.utc).isoformat(),
  reason='Preproduction acceptance failed before any game: strict GPU placement reached CPU-only RaggedTensorToVariant',
  scope='Attention kernel execution compatibility only; model equations/parameters, protocol, all checkpoints/Adam/RNG and games unchanged',
  original_project=str(old_project),project=str(project),original_launch_sha256=hashlib.sha256(original_launch_bytes).hexdigest(),
  local_launch_sha256=s['launch_sha256'],
  original_acceptance_guard=status,acceptance_games_before=0,production_games_before=0,
  strict_gpu_probe=dict(result=gpu,path=str(probe/'result.json'),sha256=sha(probe/'result.json')),
  regression_log_sha256=sha(archive/'gpu-compatibility-regression.log'),regression_tests_passed=10,
  changed_files=sorted(changed),old_source_hashes=old['source_hashes'],new_source_hashes=source_hashes,
  immutable_production_hashes=immutable,original_guard=str(old_accept_guard),original_acceptance=str(old_acceptance),
  old_manifest_hashes={n:sha(Path(a['output'])/'manifest.json') for n,a in old['arms'].items()},
  new_manifest_hashes={n:sha(archive/(n+'-manifest-after.json')) for n in old['arms']},
  validation='Ten focused tests, exact-source strict GPU forward/backward probe, CPU preflight and prepared checkpoint transfer audits passed; fresh guarded acceptance remains required',
  launched=False)
 write(archive/'amendment.json',amendment)
 evidence=file_map(archive)
 write(archive/'evidence-hashes.json',evidence)
 record['source_amendments']=[dict(name=amendment['name'],path=str(archive/'amendment.json'),sha256=sha(archive/'amendment.json'),
  evidence_hashes=str(archive/'evidence-hashes.json'),evidence_sha256=sha(archive/'evidence-hashes.json'))]
 record['preserved_files'].update(old_source)
 mutable_live={str(Path(a['output'])/fn) for a in old['arms'].values() for fn in ('report.json','checkpoints/latest.json')}
 record['preserved_files'].update({p:h for p,h in immutable.items() if p not in mutable_live})
 record['preserved_files'].update(evidence);record['preserved_files'][str(archive/'evidence-hashes.json')]=sha(archive/'evidence-hashes.json')
 # Original failed attempts stay in place and are now immutable too.
 for directory in (old_acceptance,old_accept_guard,old_accept_control,Path(old['control']),
                   base/'gpu-compatibility-probe-v1',base/'gpu-compatibility-probe-v2'):
  record['preserved_files'].update(file_map(directory))
 for p in project.rglob('*'):
  if p.is_file() and '.local' not in p.relative_to(project).parts:p.chmod(0o444)
 check_pins(immutable);check_pins(old_source);no_owned_processes()
 if remote_launch.read_bytes()!=original_launch_bytes:raise ValueError('Launch changed while staging')
 # Only source pins change in the two active manifests. Config/checkpoints and
 # cumulative reports remain byte-identical; no learner or initializer runs.
 for name,value in new_manifests.items():write(Path(old['arms'][name]['output'])/'manifest.json',value)
 write(remote_launch,record)
 check_pins(immutable);check_pins(record['preserved_files']);check_pins(old['engine_files'])
 for name,arm in record['arms'].items():
  if read(Path(arm['output'])/'manifest.json')!=new_manifests[name]:raise ValueError('Manifest publication mismatch')
print(json.dumps(record))
'''


def main():
    launch_path = HERE / 'launch.json'
    launch_bytes = launch_path.read_bytes()
    launch = json.loads(launch_bytes)
    payload = dict(launch=launch, launch_sha256=hashlib.sha256(launch_bytes).hexdigest(),
        overlays={name: base64.b64encode(path.read_bytes()).decode() for name, path in OVERLAYS.items()},
        repair_script=base64.b64encode(Path(__file__).read_bytes()).decode(),
        regression_log=base64.b64encode((HERE / 'gpu-compatibility-regression.log').read_bytes()).decode())
    # Reuse the launch's approved SSH arguments verbatim. Payload travels on
    # stdin, avoiding shell interpolation of JSON, source code or file contents.
    shell = 'source ' + shlex.quote(launch['remote']['environment_source']) + '; exec ' + shlex.join(['python3', '-c', REMOTE])
    command = shlex.join(['/bin/bash', '-lc', shell])
    result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [command],
        input=json.dumps(payload), text=True, capture_output=True, timeout=1200)
    (HERE / 'gpu-compatibility-repair-stdout.log').write_text(result.stdout)
    (HERE / 'gpu-compatibility-repair-stderr.log').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr)
    record = json.loads(result.stdout)
    # Preserve the precise local authority read before replacing it.
    backup = HERE / 'launch-before-gpu-compatibility-recovery-v1.json'
    with backup.open('xb') as stream:
        stream.write(launch_bytes)
    if launch_path.read_bytes() != launch_bytes:
        raise RuntimeError('Local launch changed during staging; inspect remote result before reconciliation')
    launch_path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(status=record['status'], project=record['project'],
        amendment=record['source_amendments'][-1], launched=False), indent=2))


if __name__ == '__main__':
    main()
