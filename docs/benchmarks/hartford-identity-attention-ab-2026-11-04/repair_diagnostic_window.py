"""Stage only the validated retained-window diagnostic and acceptance operations.

All 48 acceptance games are reused through the existing pinned recovery gate.
No training source, production state, game schedule, or numeric verifier changes.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = r'''
import ast,base64,copy,fcntl,hashlib,json,math,os,shutil,subprocess,sys
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
s=json.load(sys.stdin);old=s['launch'];base=Path(old['output']);project=Path(old['project'])
remote_launch=Path(old['remote_launch']);output=Path(old['acceptance_output']);guard=Path(old['acceptance_guard']);control=Path(old['acceptance_control'])
old_ops=Path(old['acceptance_script']).parent;ops=base/'project-acceptance-v4/scripts/hartford-attention'
archive=base/'representation-diagnostic-window-recovery-v1';probe=base/'representation-diagnostic-probe-v1'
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
def files(root):return {str(p):sha(p) for p in sorted(Path(root).rglob('*')) if p.is_file() and '.local' not in p.relative_to(root).parts}
def check(pins):
 for p,h in pins.items():
  if sha(p)!=h:raise ValueError('Preserved artifact changed: '+p)
def quiescent():
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if int(p.parent.name)==os.getpid():continue
   args=p.read_bytes().split(b'\0')
   if b'examples.train_hartford_ppo' in args:raise RuntimeError('Owned learner active')
   if any(a.startswith(str(base).encode()+b'/') and a.endswith(b'.py') for a in args):raise RuntimeError('Experiment process active')
   env=(p.parent/'environ').read_bytes().split(b'\0')
   if any(e.startswith(b'PYTHONPATH=') and str(project).encode() in e for e in env):
    if args and args[0] and (p.parent/'stat').read_text().split(') ',1)[1].split()[0]!='Z':raise RuntimeError('Experiment child active')
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
if read(remote_launch)!=old or project.name!='project-v2' or old.get('status')!='prepared':raise ValueError('Launch changed')
if guard!=base/'acceptance-guard-v3' or output!=base/'acceptance-v2':raise ValueError('Wrong prior acceptance attempt')
if archive.exists() or ops.parent.parent.exists() or old.get('representation_diagnostic'):raise FileExistsError('Diagnostic repair already exists')
if (output/'result.json').exists() or (output/'representation-diagnostic.json').exists():raise ValueError('Acceptance already contains final artifacts')
if Path(old['guard']).exists() or (base/'start-receipt.json').exists():raise ValueError('Production already attempted')
status=read(guard/'guard-status.json')
if status.get('guard_exit_code')!=1 or status.get('status') not in ('exited','stopped'):raise ValueError('Expected failed third acceptance guard')
logs='\n'.join(p.read_text(errors='replace') for p in guard.rglob('*.log'))
if not all(x in logs for x in ('FileNotFoundError','round-0010','diagnose_representation')):
 raise ValueError('Failure is not the diagnosed request for an intentionally pruned trajectory')
recovery=old['acceptance_verification_recovery']
if sha(recovery['path'])!=recovery['sha256']:raise ValueError('Original 48-game reuse amendment changed')
retained=read(recovery['path'])
if retained['output']!=str(output) or retained['expected_games']!=48 or retained['collection_validation'].get('passed') is not True:
 raise ValueError('Invalid original collection gate')
check(retained['collection_files'])
if files(output)!=retained['collection_files']:raise ValueError('Retained acceptance artifact set changed')
if list(output.rglob('failures/*.json')):raise ValueError('Acceptance contains gameplay failure')
diagnostic=read(probe/'result.json')
if (diagnostic.get('passed') is not True or diagnostic.get('source_rounds')!=[49,50]
    or diagnostic.get('source_partition')!='previous control training games only'
    or diagnostic.get('production_updates')!=0 or diagnostic.get('new_games')!=0
    or diagnostic.get('models_are_disposable') is not True or diagnostic.get('fresh_diagnostic_adam') is not True
    or diagnostic.get('learning_rate')!=.001 or diagnostic.get('epochs')!=4 or diagnostic.get('batch_size')!=32):
 raise ValueError('Standalone retained-window diagnostic did not pass unchanged fitting protocol')
if sha(probe/'diagnose_representation.py')!=hashlib.sha256(base64.b64decode(s['operations']['diagnose_representation.py'])).hexdigest():
 raise ValueError('Passed diagnostic used another source')
splits=diagnostic.get('whole_game_split',{})
if set(splits)!={'train','validation'} or len(splits['train'])!=64 or len(splits['validation'])!=32:
 raise ValueError('Diagnostic whole-game split changed')
identities=[tuple(x) for rows in splits.values() for x in rows]
if len(set(identities))!=96:raise ValueError('Diagnostic whole-game split overlaps')
for partition,each in [('train',32),('validation',16)]:
 if any(sum(x[0]==n for x in splits[partition])!=each for n in (49,50)):raise ValueError('Diagnostic retained-window sampling changed')
if set(diagnostic.get('arms',{}))!={'control','attention'}:raise ValueError('Incomplete diagnostic arms')
def finite(v):
 if isinstance(v,float) and not math.isfinite(v):raise ValueError('Nonfinite standalone diagnostic')
 if isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
finite(diagnostic);check(diagnostic['artifact_hashes_before_and_after'])
for name,arm in old['arms'].items():
 path=str(Path(arm['output'])/'checkpoints/round-0000/policy.keras')
 if diagnostic['artifact_hashes_before_and_after'].get(path)!=arm['initial_checkpoint_hashes']['policy.keras']:
  raise ValueError('Standalone diagnostic did not use the pinned initial policy: '+name)
old_rounds=[]
for node in ast.walk(ast.parse((old_ops/'diagnose_representation.py').read_text())):
 if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='number' and isinstance(node.iter,ast.Tuple):
  value=ast.literal_eval(node.iter)
  if all(type(n) is int for n in value):old_rounds.append(list(value))
if len(old_rounds)!=1 or 10 not in old_rounds[0]:raise ValueError('Original diagnostic sampling window is ambiguous')

quiescent()
with ExitStack() as locks:
 for p in [base/'launch-admission.lock',base/'orchestrator.lock',*[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
  f=locks.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 quiescent();launch_bytes=remote_launch.read_bytes()
 source={str(project/p):h for p,h in old['source_hashes'].items()}
 check(source);check(old['preserved_files']);check(old['engine_files'])
 immutable={}
 for name,arm in old['arms'].items():
  root=Path(arm['output']);report=read(root/'report.json');manifest=read(root/'manifest.json')
  if (report.get('status')!='prepared' or report.get('completed_games')!=0 or report.get('rounds') or report.get('evaluations')
      or set(report.get('checkpoints',{}))!={'0'} or report['config']!=arm['config'] or manifest['config']!=arm['config']):
   raise ValueError('Production arm is not unchanged prepared state')
  if sorted(p.name for p in (root/'checkpoints').glob('round-*'))!=['round-0000']:raise ValueError('Unexpected arm checkpoint')
  if (root/'rollouts').exists() and any((root/'rollouts').iterdir()):raise ValueError('Production rollouts exist')
  for fn,h in arm['initial_checkpoint_hashes'].items():immutable[str(root/'checkpoints/round-0000'/fn)]=h
  for fn in ('manifest.json','report.json','checkpoints/latest.json','fork-provenance.json','attention-transfer.json'):
   if (root/fn).exists():immutable[str(root/fn)]=sha(root/fn)
 check(immutable)
 code="""import json,sys
from pathlib import Path
from examples import train_hartford_ppo as driver
from patchwork_automaton.rl.standard_ppo import validate_collection
s=json.load(sys.stdin);output=Path(s['output']);schedule=json.loads((output/'collection/schedule.json').read_text())
rows=driver.read_collection(output/'collection',schedule,0)
if len(schedule)!=48 or len(rows)!=48 or set(rows)!={g['index'] for g in schedule}:raise ValueError('Incomplete retained collection')
validate_collection(sorted(rows.values(),key=lambda row:row['index']),schedule,0)
if len(list((output/'collection/results').glob('*.json')))!=48:raise ValueError('Extra result artifact')
print(json.dumps(dict(passed=True,games=48,new_games=0,trajectories=sum(len(r['trajectories']) for r in rows.values()))))
"""
 validation=subprocess.run([old['remote']['venv_python'],'-c',code],input=json.dumps(dict(output=str(output))),
  cwd=project,env=dict(os.environ,**dict(old['environment'],CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')),
  capture_output=True,text=True,timeout=180)
 if validation.returncode:raise RuntimeError('Retained collection validation failed: '+validation.stderr)
 validated=json.loads(validation.stdout)
 if validated.get('passed') is not True or validated.get('games')!=48:raise ValueError('Incomplete retained validation')
 check(retained['collection_files']);check(immutable);check(diagnostic['artifact_hashes_before_and_after'])
 archive.mkdir();(archive/'launch-before.json').write_bytes(launch_bytes)
 (archive/'repair_diagnostic_window.py').write_bytes(base64.b64decode(s['repair_script']))
 (archive/'collection-validation-stdout.log').write_text(validation.stdout);(archive/'collection-validation-stderr.log').write_text(validation.stderr)
 for label,path in [('acceptance-v2',output),('guard-v3',guard),('control-v3',control),('operations-v3',old_ops),('standalone-diagnostic',probe)]:
  shutil.copytree(path,archive/label,symlinks=True)
 for name,arm in old['arms'].items():
  root=Path(arm['output']);folder=archive/name;folder.mkdir()
  for fn in ('manifest.json','report.json','fork-provenance.json','attention-transfer.json'):
   if (root/fn).exists():shutil.copy2(root/fn,folder/fn)
  shutil.copytree(root/'checkpoints/round-0000',folder/'checkpoint-zero');shutil.copy2(root/'checkpoints/latest.json',folder/'latest.json')
 write(archive/'source-hashes.json',source);write(archive/'production-before-hashes.json',immutable)
 shutil.copytree(old_ops,ops,symlinks=True)
 for name in ('acceptance.py','diagnose_representation.py'):
  p=ops/name;p.unlink();p.write_bytes(base64.b64decode(s['operations'][name]))
 for p in ops.glob('*.py'):compile(p.read_text(),str(p),'exec');p.chmod(0o444)
 new_guard=base/'acceptance-guard-v4';new_control=base/'acceptance-launch-v4'
 if new_guard.exists() or new_control.exists():raise FileExistsError('Fresh acceptance paths exist')
 amendment=dict(schema=1,name='representation-diagnostic-window-recovery-v1',created_at=datetime.now(timezone.utc).isoformat(),
  reason='Post-update acceptance diagnostic requested round-10 trajectories intentionally removed by two-round retention',
  scope='Diagnostic sampling window uses retained rounds49/50 with unchanged 64/32 whole-game counts and fitting settings; no training protocol/source change',
  original_launch_sha256=hashlib.sha256(launch_bytes).hexdigest(),local_launch_sha256=s['local_launch_sha256'],
  original_guard_status=status,original_guard=str(guard),original_operations=str(old_ops),new_operations=str(ops),
  source_files=source,production_before_hashes=immutable,collection_files=retained['collection_files'],
  collection_validation=validated,acceptance_verification_recovery=recovery,
  old_diagnostic_rounds=old_rounds[0],new_diagnostic_rounds=[49,50],whole_game_training=64,whole_game_validation=32,
  diagnostic=dict(path=str(probe/'result.json'),sha256=sha(probe/'result.json'),source_sha256=sha(probe/'diagnose_representation.py')),
  operations_files=files(ops),new_acceptance_guard=str(new_guard),new_acceptance_control=str(new_control),
  new_games=0,production_updates=0,launched=False)
 write(archive/'amendment.json',amendment)
 evidence=files(archive);write(archive/'evidence-hashes.json',evidence)
 record=copy.deepcopy(old)
 record.update(acceptance_script=str(ops/'acceptance.py'),acceptance_guard=str(new_guard),acceptance_control=str(new_control),
  representation_diagnostic=dict(path=str(probe/'result.json'),sha256=sha(probe/'result.json')),
  representation_diagnostic_recovery=dict(path=str(archive/'amendment.json'),sha256=sha(archive/'amendment.json')))
 record['preserved_files'].update(files(old_ops));record['preserved_files'].update(files(ops));record['preserved_files'].update(files(guard))
 record['preserved_files'].update(files(control));record['preserved_files'].update(files(probe));record['preserved_files'].update(evidence)
 record['preserved_files'][str(archive/'evidence-hashes.json')]=sha(archive/'evidence-hashes.json')
 mutable={str(Path(a['output'])/fn) for a in old['arms'].values() for fn in ('report.json','checkpoints/latest.json')}
 record['preserved_files'].update({p:h for p,h in immutable.items() if p not in mutable})
 check(immutable);check(source);check(retained['collection_files']);check(diagnostic['artifact_hashes_before_and_after']);quiescent()
 if remote_launch.read_bytes()!=launch_bytes:raise ValueError('Launch changed while staging')
 write(remote_launch,record)
 if record['acceptance_verification_recovery']!=old['acceptance_verification_recovery']:raise AssertionError('Original reuse gate changed')
 check(immutable);check(record['preserved_files'])
print(json.dumps(record))
'''


def main():
    launch_path=HERE/'launch.json';original=launch_path.read_bytes();launch=json.loads(original)
    payload=dict(launch=launch,local_launch_sha256=hashlib.sha256(original).hexdigest(),
        repair_script=base64.b64encode(Path(__file__).read_bytes()).decode(),
        operations={n:base64.b64encode((HERE/n).read_bytes()).decode() for n in ('acceptance.py','diagnose_representation.py')})
    shell='source '+shlex.quote(launch['remote']['environment_source'])+'; exec '+shlex.join(['python3','-c',REMOTE])
    result=subprocess.run(launch['remote']['ssh_argv_prefix']+[shlex.join(['/bin/bash','-lc',shell])],
        input=json.dumps(payload),capture_output=True,text=True,timeout=1200)
    (HERE/'diagnostic-window-repair-stdout.log').write_text(result.stdout);(HERE/'diagnostic-window-repair-stderr.log').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    record=json.loads(result.stdout)
    with (HERE/'launch-before-representation-diagnostic-window-recovery-v1.json').open('xb') as f:f.write(original)
    if launch_path.read_bytes()!=original:raise RuntimeError('Local launch changed; inspect remote result')
    launch_path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(staged=True,launched=False,new_games=0,recovery=record['representation_diagnostic_recovery']),indent=2))


if __name__=='__main__':main()
