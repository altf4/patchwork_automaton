"""Resume the explicit checkpoint-5 user pause under fresh guarded controls."""
import base64
import json
from pathlib import Path
import shlex
import subprocess

BASE=Path(__file__).resolve().parent
REMOTE=r'''
from contextlib import ExitStack
from datetime import datetime,timezone
import base64,fcntl,hashlib,json,os,shlex,shutil,subprocess,sys
from pathlib import Path
payload=json.load(sys.stdin);old=payload['launch'];base=Path(old['output'])
sys.path.insert(0,str(Path(old['evaluation']['script']).parent))
from audit_training import verify_static,finite_checkpoint,sha,read
from examples.train_hartford_ppo import checkpoint_hashes,restore_history
def write(p,value):
 p=Path(p);tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def no_learner():
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if b'examples.train_hartford_ppo' in p.read_bytes().split(b'\0'):raise RuntimeError('Owned learner remains active')
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
with ExitStack() as locks:
 lock=locks.enter_context((base/'orchestrator.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 no_learner();verify_static(old)
 if shutil.disk_usage(base).free<32*1024**3:raise RuntimeError('Insufficient free disk')
 if int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))<1536*1024:raise RuntimeError('Insufficient physical memory')
 guard=read(Path(old['guard'])/'guard-status.json');pause=read(base/'user-pause-v1/result.json')
 if (guard['status']!='stopped' or guard.get('reason')!='signal' or guard.get('signal')!=15
     or guard.get('guard_exit_code')!=143 or not pause.get('checkpoint_boundary')
     or pause['status']!='paused'):raise ValueError('Missing clean checkpoint-boundary user pause')
 if not guard['windows_awake']['release'].get('graceful_release'):raise ValueError('Old wake helper is not released')
 for path,digest in pause['archive_hashes'].items():
  if sha(path)!=digest:raise ValueError('Pause evidence changed: '+path)
 reports={}
 for name,arm in old['arms'].items():
  root=Path(arm['output']);lock=locks.enter_context((root/'run.lock').open('a'))
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  report=read(root/'report.json');reports[name]=report
  expected=50000 if name=='control' else 5000
  if report['completed_games']!=expected or report['status']!=('complete' if name=='control' else 'running'):raise ValueError('Unexpected arm state')
  for number,pins in report['checkpoints'].items():
   cp=root/'checkpoints'/('round-'+number.zfill(4))
   if checkpoint_hashes(cp)!=pins:raise ValueError('Committed checkpoint changed')
   finite_checkpoint(cp)
  for row in report['rounds']:
   if sha(row['games_file'])!=row['games_sha256']:raise ValueError('Committed games changed')
  if list((root/'rollouts').glob('round-*/failures/*.json')):raise ValueError('Unresolved game failure')
  retained=read(base/'user-pause-v1'/name/'retained-rollout-hashes.json')
  for relative,digest in retained.items():
   if sha(root/relative)!=digest:raise ValueError('Retained rollout changed: '+relative)
  copy=json.loads(json.dumps(report))
  if restore_history(copy,root/'checkpoints',report['config'])!=expected//1000:raise ValueError('History does not match pause')
  if copy!=report:raise ValueError('Report needs investigation before resume')
 control=base/'run-resume-v1-launch';newguard=base/'run-resume-v1-guard'
 if control.exists() or newguard.exists():raise FileExistsError('Resume already staged; inspect instead of duplicate launch')
 control.mkdir();ops=control/'ops';ops.mkdir()
 write(control/'launch-before.json',old)
 for name in ('audit_training.py','evaluate.py'):
  shutil.copy2(Path(old['evaluation']['script']).with_name(name),ops/name)
 (ops/'run_suite.py').write_bytes(base64.b64decode(payload['orchestrator'],validate=True))
 subprocess.run([old['remote']['venv_python'],'-c','import ast,sys; ast.parse(open(sys.argv[1]).read())',str(ops/'run_suite.py')],check=True)
 record=dict(schema=1,user_authorized_resume=True,requested_at=datetime.now(timezone.utc).isoformat(),
  reason='User requested resume and hourly health checks',paused_gae_round=5,
  paused_gae_checkpoints=reports['gae']['checkpoints'],control_games_preserved=50000,
  gae_games_preserved=5000,old_guard=old['guard'],old_guard_exit_code=143,
  paused_at=pause['paused_at'],training_source_unchanged=True,ordinary_resume=True,
  focused_orchestrator_tests_passed=3,initial_optimizers_and_rng_preserved=True,
  protocol_unchanged=True,completed_games_replayed=0)
 write(control/'resume-record.json',record)
 launch=json.loads(json.dumps(old))
 launch.update(status='resuming',guard=str(newguard),control=str(control),
  launcher=str(control/'launch.sh'),session='hartford-identity-gae-ab-resume-v1',
  resume_record=str(control/'resume-record.json'),orchestration_script=str(ops/'run_suite.py'),
  pause_resume_history=dict(record=str(control/'resume-record.json'),previous_launch=str(control/'launch-before.json'),
   previous_guard=old['guard']))
 launch['evaluation'].update(script=str(ops/'evaluate.py'),guard=str(newguard))
 for p in [*(ops.iterdir()),control/'launch-before.json',control/'resume-record.json']:
  launch['preserved_files'][str(p)]=sha(p);p.chmod(0o444)
 for p in Path(old['guard']).rglob('*'):
  if p.is_file():launch['preserved_files'][str(p)]=sha(p)
 for name,report in reports.items():
  for number,pins in report['checkpoints'].items():
   for filename,digest in pins.items():
    launch['preserved_files'][str(Path(old['arms'][name]['output'])/'checkpoints'/('round-'+number.zfill(4))/filename)]=digest
  if name=='control':
   for filename in ('report.json','manifest.json','progress.json','checkpoints/latest.json'):
    path=Path(old['arms'][name]['output'])/filename;launch['preserved_files'][str(path)]=sha(path)
   path=base/'control-audit.json';launch['preserved_files'][str(path)]=sha(path)
 command=[old['remote']['venv_python'],'-u',str(ops/'run_suite.py'),'--launch',old['remote_launch']]
 write(control/'command.json',command)
 supervised=list(old['supervisor_argv'])
 supervised[supervised.index('--root')+1]=str(newguard)
 supervised[supervised.index('--command')+1]=str(control/'command.json')
 shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
 shell+=['export '+k+'='+shlex.quote(v) for k,v in old['environment'].items()]
 shell+=['cd '+shlex.quote(old['project']),'exec '+shlex.join(supervised)]
 (control/'launch.sh').write_text('\n'.join(shell)+'\n')
 subprocess.run(['/bin/bash','-n',str(control/'launch.sh')],check=True)
 launch.update(command_argv=command,supervisor_argv=supervised)
 verify_static(launch);no_learner()
 write(base/'launch.json',launch)
 write(base/'pause-request.json',dict(status='resume_authorized',resumed_at=record['requested_at'],
  previous_pause=str(base/'user-pause-v1/result.json'),resume_record=str(control/'resume-record.json')))
 subprocess.run(['tmux','new-session','-d','-s',launch['session'],'/bin/bash '+shlex.quote(launch['launcher'])],check=True)
 write(control/'start-receipt.json',dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
  resumed_from_checkpoint=5,control_retrained=False,guard=str(newguard)))
 print(json.dumps(launch))
'''

def main():
    launch=json.loads((BASE/'launch.json').read_text())
    command=shlex.join(['env',*[f'{k}={v}' for k,v in launch['environment'].items()],
        launch['remote']['venv_python'],'-c',REMOTE])
    payload=dict(launch=launch,orchestrator=base64.b64encode((BASE/'resume_suite.py').read_bytes()).decode())
    result=subprocess.run(launch['remote']['ssh_argv_prefix']+[command],input=json.dumps(payload),
        text=True,capture_output=True,timeout=240)
    (BASE/'resume-stdout.log').write_text(result.stdout);(BASE/'resume-stderr.log').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    updated=json.loads(result.stdout)
    original=BASE/'launch-before-resume-v1.json'
    if original.exists():raise FileExistsError('Local resume already recorded')
    original.write_text(json.dumps(launch,indent=2)+'\n')
    (BASE/'launch.json').write_text(json.dumps(updated,indent=2)+'\n')
    print(json.dumps({k:updated[k] for k in ('status','project','guard','control','resume_record')},indent=2))

if __name__=='__main__':main()
