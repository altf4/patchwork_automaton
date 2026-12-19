"""Stage an operations-only continuation of 48 retained acceptance games.

Never launches a process or collects a game. Requires independently validated
numerical diagnosis, unchanged production CP0, and a complete retained schedule.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = r'''
import base64,copy,fcntl,hashlib,json,math,os,shlex,shutil,subprocess,sys
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
s=json.load(sys.stdin);old=s['launch'];base=Path(old['output']);project=Path(old['project'])
archive=base/'acceptance-numerical-verification-v1';ops=base/'project-acceptance-v3/scripts/hartford-attention'
remote_launch=Path(old['remote_launch']);output=Path(old['acceptance_output'])
old_guard=Path(old['acceptance_guard']);old_control=Path(old['acceptance_control'])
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
def files(root):
 return {str(p):sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file() and '.local' not in p.relative_to(root).parts}
def check(pins):
 for p,h in pins.items():
  if sha(p)!=h:raise ValueError('Artifact changed: '+p)
def quiescent():
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if int(p.parent.name)==os.getpid():continue
   args=p.read_bytes().split(b'\0')
   if b'examples.train_hartford_ppo' in args:raise RuntimeError('Owned learner active')
   if any(a.startswith(str(base).encode()+b'/') and a.endswith(b'.py') for a in args):raise RuntimeError('Experiment process active')
   env=(p.parent/'environ').read_bytes().split(b'\0')
   if any(e.startswith(b'PYTHONPATH=') and str(project).encode() in e for e in env):
    if args and args[0] and (p.parent/'stat').read_text().split(') ',1)[1].split()[0]!='Z':
     raise RuntimeError('Experiment child environment remains active')
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
if read(remote_launch)!=old or project.name!='project-v2' or old.get('status')!='prepared':
 raise ValueError('Authoritative experiment state changed')
if old.get('acceptance_verification_recovery') or archive.exists() or ops.parent.parent.exists():
 raise FileExistsError('Recovery already staged; never repeat adoption')
if output!=base/'acceptance-v2' or old_guard!=base/'acceptance-guard-v2':raise ValueError('Wrong retained acceptance attempt')
if (output/'result.json').exists() or Path(old['guard']).exists() or (base/'start-receipt.json').exists():
 raise ValueError('Acceptance or production already completed/started')
status=read(old_guard/'guard-status.json')
if status.get('guard_exit_code')!=1 or status.get('status') not in ('exited','stopped'):
 raise ValueError('Expected postcollection verifier exit 1')
logs='\n'.join(p.read_text(errors='replace') for p in old_guard.rglob('*.log'))
if 'assert_array_equal' not in logs or 'Not equal to tolerance' not in logs and 'Arrays are not equal' not in logs:
 raise ValueError('Original failure is not the diagnosed numerical output assertion')
if list(output.rglob('failures/*.json')):raise ValueError('Acceptance contains gameplay failures')
diagnosis_path=Path(s['diagnosis_path']);diagnosis=read(diagnosis_path)
if diagnosis!=s['diagnosis'] or diagnosis.get('passed') is not True:
 raise ValueError('Numerical diagnosis did not pass or differs from local evidence')
if diagnosis.get('source_sha256')!=sha(project/'src/patchwork_automaton/neural/compact_attention_model.py'):
 raise ValueError('Numerical diagnosis used another model source')
if diagnosis.get('initial_checkpoints')!={n:a['initial_checkpoint_hashes'] for n,a in old['arms'].items()}:
 raise ValueError('Numerical diagnosis used other checkpoint state')
tolerances=diagnosis.get('tolerances',{})
if set(tolerances)!={'rtol','atol'} or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in tolerances.values()):
 raise ValueError('Diagnosis has no fixed finite numerical tolerances')
if tolerances!={'rtol':5e-6,'atol':2e-6}:raise ValueError('Diagnosis changed the reviewed numerical comparison bounds')
# Prevent copying unrelated data if a mistakenly broad diagnostic path is supplied.
if diagnosis_path.parent.parent!=base or not diagnosis_path.parent.name.startswith('acceptance-'):
 raise ValueError('Expected a dedicated experiment numerical-diagnosis directory')
quiescent()
with ExitStack() as locks:
 for p in [base/'launch-admission.lock',base/'orchestrator.lock',*[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
  f=locks.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 quiescent();launch_bytes=remote_launch.read_bytes()
 source={str(project/p):h for p,h in old['source_hashes'].items()}
 check(source);check(old['preserved_files']);check(old['engine_files'])
 immutable={};manifests={}
 for name,arm in old['arms'].items():
  root=Path(arm['output']);report=read(root/'report.json');manifest=read(root/'manifest.json')
  if (report.get('status')!='prepared' or report.get('completed_games')!=0 or report.get('rounds')
      or report.get('evaluations') or set(report.get('checkpoints',{}))!={'0'}):raise ValueError('Arm already trained')
  if report['config']!=arm['config'] or manifest['config']!=arm['config']:raise ValueError('Arm configuration changed')
  if sorted(p.name for p in (root/'checkpoints').glob('round-*'))!=['round-0000']:raise ValueError('Unexpected arm checkpoint')
  if (root/'rollouts').exists() and any((root/'rollouts').iterdir()):raise ValueError('Production rollouts exist')
  for fn,h in arm['initial_checkpoint_hashes'].items():immutable[str(root/'checkpoints/round-0000'/fn)]=h
  for fn in ('manifest.json','report.json','checkpoints/latest.json','fork-provenance.json','attention-transfer.json'):
   if (root/fn).exists():immutable[str(root/fn)]=sha(root/fn)
  manifests[name]=manifest
 check(immutable)
 before_files=files(output)
 if not before_files:raise ValueError('No retained acceptance evidence')
 validation=r"""
import json,sys
from pathlib import Path
from examples import train_hartford_ppo as driver
from patchwork_automaton.rl.standard_ppo import validate_collection
s=json.load(sys.stdin);launch=s['launch'];output=Path(launch['acceptance_output'])
config=dict(launch['arms']['attention']['config'],seed=launch['acceptance_seed'])
planned=driver.planned_training(config,1);script=[g for g in planned if g['opponent_kind']=='scripted'];selected=[]
for deck in ('mono-green-landfall','izzet-prowess','bw-lifegain'):
 for seat in (0,1):
  for start in ('P0','P1'):
   selected.append(next(g for g in script if (g['opponent_deck'],g['learner_seat'],g['starting_player'])==(deck,seat,start)))
versions=sorted({g['opponent_version'] for g in planned if g['opponent_kind']=='frozen_neural'})
for version in versions:selected.extend([g for g in planned if g['opponent_kind']=='frozen_neural' and g['opponent_version']==version][:9])
paths={0:Path(launch['arms']['attention']['output'])/'checkpoints/round-0000/policy.keras'}
paths.update({int(n):Path(v['path'])/'policy.keras' for n,v in config['fork']['external_opponents'].items()})
for g in selected:
 if g['opponent_kind']=='frozen_neural':g['opponent_checkpoint_sha256']=driver.sha256(paths[g['opponent_version']])
if len(selected)!=48 or len({g['index'] for g in selected})!=48:raise ValueError('Invalid expected acceptance schedule')
if json.loads((output/'collection/schedule.json').read_text())!=selected:raise ValueError('Retained schedule changed')
rows=driver.read_collection(output/'collection',selected,0)
if set(rows)!={g['index'] for g in selected}:raise ValueError('Missing or extra retained acceptance outcome')
ordered=sorted(rows.values(),key=lambda row:row['index']);validate_collection(ordered,selected,0)
if len(list((output/'collection/results').glob('*.json')))!=48:raise ValueError('Extra result artifact')
if list(output.rglob('failures/*.json')):raise ValueError('Gameplay failure exists')
print(json.dumps(dict(passed=True,games=48,new_games=0,scripted_games=12,neural_games=36,
 seed_min=min(g['seed'] for g in selected),seed_max=max(g['seed'] for g in selected),
 indices=sorted(rows),schedule_sha256=driver.sha256(output/'collection/schedule.json'),
 trajectories_checked=sum(len(r['trajectories']) for r in ordered))))
"""
 result=subprocess.run([old['remote']['venv_python'],'-c',validation],input=json.dumps(dict(launch=old)),
  cwd=project,env=dict(os.environ,**dict(old['environment'],CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')),
  text=True,capture_output=True,timeout=180)
 if result.returncode:raise RuntimeError('Retained-game validation failed: '+result.stderr)
 validated=json.loads(result.stdout)
 if validated.get('passed') is not True or validated.get('games')!=48:raise ValueError('Incomplete retained-game validation')
 if files(output)!=before_files:raise ValueError('Read-only validation altered acceptance artifacts')
 archive.mkdir();(archive/'launch-before.json').write_bytes(launch_bytes)
 (archive/'repair_acceptance_verification.py').write_bytes(base64.b64decode(s['repair_script']))
 (archive/'diagnosis-local.json').write_bytes(base64.b64decode(s['diagnosis_local_bytes']))
 (archive/'retained-validation-stdout.log').write_text(result.stdout);(archive/'retained-validation-stderr.log').write_text(result.stderr)
 for label,path in [('acceptance-v2',output),('acceptance-guard-v2',old_guard),('acceptance-control-v2',old_control),
                    ('numerical-diagnosis',diagnosis_path.parent)]:shutil.copytree(path,archive/label,symlinks=True)
 for fn in ('accept-receipt.json','suite-progress.json'):
  if (base/fn).exists():shutil.copy2(base/fn,archive/fn)
 for name,arm in old['arms'].items():
  root=Path(arm['output']);folder=archive/name;folder.mkdir()
  for fn in ('manifest.json','report.json','fork-provenance.json','attention-transfer.json'):
   if (root/fn).exists():shutil.copy2(root/fn,folder/fn)
  shutil.copytree(root/'checkpoints/round-0000',folder/'checkpoint-zero');shutil.copy2(root/'checkpoints/latest.json',folder/'latest.json')
 write(archive/'source-hashes.json',source);write(archive/'collection-hashes.json',before_files)
 write(archive/'production-before-hashes.json',immutable)
 ops.mkdir(parents=True)
 for name in ('audit_training.py','diagnose_representation.py'):
  shutil.copy2(project/'scripts/hartford-attention'/name,ops/name)
 for name in ('acceptance.py','manage.py'):(ops/name).write_bytes(base64.b64decode(s['operations'][name]))
 for p in ops.iterdir():
  compile(p.read_text(),str(p),'exec');p.chmod(0o444)
 operations_files=files(ops)
 guard=base/'acceptance-guard-v3';control=base/'acceptance-launch-v3'
 if guard.exists() or control.exists():raise FileExistsError('Fresh acceptance guard/control already exist')
 amendment=dict(schema=1,name='acceptance-numerical-verification-v1',created_at=datetime.now(timezone.utc).isoformat(),
  original_launch_sha256=hashlib.sha256(launch_bytes).hexdigest(),local_launch_sha256=s['local_launch_sha256'],
  reason='All 48 native acceptance games succeeded; postcollection bitwise GPU output comparison rejected diagnosed floating-point roundoff',
  scope='Operations-only numerical verifier continuation; no model/training source or rules/limits changed and no successful game replay',
  output=str(output),expected_games=48,collection_files=before_files,collection_sha256=sha(archive/'collection-hashes.json'),
  collection_validation=validated,original_guard=str(old_guard),original_guard_status=status,
  diagnosis=dict(path=str(diagnosis_path),sha256=sha(diagnosis_path),result=diagnosis),tolerances=tolerances,
  source_files=source,initial_checkpoints={n:a['initial_checkpoint_hashes'] for n,a in old['arms'].items()},
  production_before_hashes=immutable,operations_files=operations_files,
  new_acceptance_guard=str(guard),new_acceptance_control=str(control),new_acceptance_script=str(ops/'acceptance.py'),
  games_to_collect=0,ephemeral_updates_only=True,launched=False)
 write(archive/'amendment.json',amendment)
 evidence=files(archive);write(archive/'evidence-hashes.json',evidence)
 record=copy.deepcopy(old)
 record.update(acceptance_guard=str(guard),acceptance_control=str(control),acceptance_script=str(ops/'acceptance.py'),
  acceptance_verification_recovery=dict(path=str(archive/'amendment.json'),sha256=sha(archive/'amendment.json')))
 # The current model/training project, launch command, production guard/control,
 # environment and both manifests are intentionally left byte-for-byte unchanged.
 record['preserved_files'].update(source);record['preserved_files'].update(before_files)
 record['preserved_files'].update(files(old_guard));record['preserved_files'].update(files(old_control))
 record['preserved_files'].update(files(diagnosis_path.parent));record['preserved_files'].update(operations_files)
 record['preserved_files'].update(evidence);record['preserved_files'][str(archive/'evidence-hashes.json')]=sha(archive/'evidence-hashes.json')
 mutable={str(Path(a['output'])/fn) for a in old['arms'].values() for fn in ('report.json','checkpoints/latest.json')}
 record['preserved_files'].update({p:h for p,h in immutable.items() if p not in mutable})
 check(immutable);check(source);check(before_files);quiescent()
 if remote_launch.read_bytes()!=launch_bytes:raise ValueError('Launch changed while staging')
 write(remote_launch,record)
 check(immutable);check(record['preserved_files'])
print(json.dumps(record))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnosis', required=True, help='Remote validated numerical diagnosis result.json')
    parser.add_argument('--diagnosis-copy', required=True, type=Path, help='Local exact diagnosis evidence copy')
    args = parser.parse_args()
    launch_path = HERE / 'launch.json'; original = launch_path.read_bytes(); launch = json.loads(original)
    diagnosis_bytes = args.diagnosis_copy.read_bytes()
    payload = dict(launch=launch, local_launch_sha256=hashlib.sha256(original).hexdigest(),
        diagnosis_path=args.diagnosis, diagnosis=json.loads(diagnosis_bytes),
        diagnosis_local_bytes=base64.b64encode(diagnosis_bytes).decode(),
        repair_script=base64.b64encode(Path(__file__).read_bytes()).decode(),
        operations={name: base64.b64encode((HERE / name).read_bytes()).decode() for name in ('acceptance.py', 'manage.py')})
    shell = 'source ' + shlex.quote(launch['remote']['environment_source']) + '; exec ' + shlex.join(['python3', '-c', REMOTE])
    result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-lc', shell])],
        input=json.dumps(payload), text=True, capture_output=True, timeout=1200)
    (HERE / 'acceptance-verification-repair-stdout.log').write_text(result.stdout)
    (HERE / 'acceptance-verification-repair-stderr.log').write_text(result.stderr)
    if result.returncode: raise RuntimeError(result.stderr)
    record = json.loads(result.stdout)
    with (HERE / 'launch-before-acceptance-numerical-verification-v1.json').open('xb') as stream: stream.write(original)
    if launch_path.read_bytes() != original: raise RuntimeError('Local launch changed during staging; inspect remote record')
    launch_path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(staged=True, launched=False, games_to_collect=0,
        recovery=record['acceptance_verification_recovery'], acceptance_script=record['acceptance_script']), indent=2))


if __name__ == '__main__':
    main()
