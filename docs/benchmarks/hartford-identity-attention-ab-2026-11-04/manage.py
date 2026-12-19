"""Start a prepared guarded experiment or its separate plumbing acceptance."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

BASE=Path(__file__).resolve().parent
REMOTE=r'''
import fcntl,json,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
s=json.load(sys.stdin);launch=s['launch'];base=Path(launch['output'])
sys.path.insert(0,str(Path(launch['evaluation']['script']).parent))
from audit_training import verify_static, validate_matched_configs, sha
with (base/'launch-admission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify_static(launch);validate_matched_configs(launch)
 if shutil.disk_usage(base).free<32*1024**3:raise RuntimeError('Disk admission: need 32 GiB free')
 if int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))<1536*1024:raise RuntimeError('Physical memory admission: need 1536 MiB available')
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if b'examples.train_hartford_ppo' in path.read_bytes().split(b'\0'):raise RuntimeError('Owned learner active')
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 if s['action']=='accept':
  guard=Path(launch.get('acceptance_guard',base/'acceptance-guard-v1'));control=Path(launch.get('acceptance_control',base/'acceptance-launch-v1'))
  if guard.exists() or control.exists():raise FileExistsError('Acceptance already attempted')
  control.mkdir()
  command=[launch['remote']['venv_python'],'-u',launch.get('acceptance_script',str(Path(launch['evaluation']['script']).with_name('acceptance.py'))),'--launch',launch['remote_launch']]
  (control/'command.json').write_text(json.dumps(command))
  supervised=list(launch['supervisor_argv'])
  supervised[supervised.index('--root')+1]=str(guard)
  supervised[supervised.index('--command')+1]=str(control/'command.json')
  shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(launch['remote']['environment_source'])]
  shell+=['export '+k+'='+shlex.quote(v) for k,v in launch['environment'].items()]
  shell+=['cd '+shlex.quote(launch['project']),'exec '+shlex.join(supervised)]
  launcher=control/'launch.sh';launcher.write_text('\n'.join(shell)+'\n')
  session=launch['session']+'-'+guard.name
 else:
  guard=Path(launch['guard']);launcher=Path(launch['launcher']);session=launch['session']
  acceptance_output=Path(launch.get('acceptance_output',base/'acceptance-v1'))
  accepted=json.loads((acceptance_output/'result.json').read_text())
  status=json.loads((Path(launch.get('acceptance_guard',base/'acceptance-guard-v1'))/'guard-status.json').read_text())
  diagnostic=json.loads((acceptance_output/'representation-diagnostic.json').read_text())
  if diagnostic.get('passed') is not True:raise ValueError('Saved-game diagnostic must pass')
  if sha(acceptance_output/'representation-diagnostic.json')!=accepted['diagnostic_sha256']:raise ValueError('Diagnostic evidence changed')
  if accepted.get('passed') is not True or status.get('guard_exit_code')!=0:raise ValueError('Acceptance must pass under the guard')
  if guard.exists() or (base/'start-receipt.json').exists():raise FileExistsError('Production launch already attempted')
  for name,arm in launch['arms'].items():
   if json.loads((Path(arm['output'])/'report.json').read_text())['status']!='prepared':raise ValueError('Arm already started')
   for filename,digest in arm['initial_checkpoint_hashes'].items():
    if sha(Path(arm['output'])/'checkpoints/round-0000'/filename)!=digest:raise ValueError('Prepared checkpoint changed after acceptance')
 subprocess.run(['/bin/bash','-n',str(launcher)],check=True)
 subprocess.run(['tmux','new-session','-d','-s',session,'/bin/bash '+shlex.quote(str(launcher))],check=True)
 receipt=dict(status='running',action=s['action'],guard=str(guard),started_at=datetime.now(timezone.utc).isoformat())
 (base/(s['action']+'-receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('accept','start'))
    args=parser.parse_args();launch=json.loads((BASE/'launch.json').read_text())
    command=shlex.join(['env',*[f'{k}={v}' for k,v in launch['environment'].items()],
        launch['remote']['venv_python'],'-c',REMOTE])
    result=subprocess.run(launch['remote']['ssh_argv_prefix']+[command],
        input=json.dumps(dict(launch=launch,action=args.action)),text=True,capture_output=True,timeout=180)
    (BASE/(args.action+'-stderr.log')).write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    value=json.loads(result.stdout);(BASE/(args.action+'-receipt.json')).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2))

if __name__=='__main__':main()
