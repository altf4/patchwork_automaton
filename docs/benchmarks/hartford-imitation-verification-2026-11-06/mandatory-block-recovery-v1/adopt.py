"""Freeze and admit the narrow mandatory-block teacher recovery once."""
import argparse
import base64
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[2]
spec = importlib.util.spec_from_file_location('imitation_manage', ROOT/'manage.py')
manage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manage)

STAGE = r'''
import base64,fcntl,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['launch'];base=Path(old['output']);control=base/'mandatory-block-recovery-v1';project=base/'project-v2';selected=base/'results-recovery-v1'
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
with (base/'run.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 guard=json.loads((Path(old['guard'])/'guard-status.json').read_text())
 assert guard['status']=='exited' and guard['guard_exit_code']==1
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=f.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(a.endswith(('/verify_hartford_imitation.py','/run_verification.py','/recovery_run.py','/validate_failed_state.py')) for a in args[1:]),str(f)
 assert not control.exists() and not project.exists() and not selected.exists()
 assert shutil.disk_usage(base).free>=32*2**30
 assert sha(old['preservation_manifest'])==old['preservation_sha256']
 pins=json.loads(Path(old['preservation_manifest']).read_text());pins.update(old['operation_hashes'])
 for name,digest in pins.items():assert sha(name)==digest,name
 pins.update({str(f):sha(f) for f in base.rglob('*') if f.is_file()})
 rows={}
 for f in (base/'results-v1/teacher-games').glob('game-*/outcome.json'):
  row=json.loads(f.read_text());rows[row['index']]=(f,row)
 good={i:v for i,v in rows.items() if v[1]['status'] in ('win','loss','draw')}
 bad={i:v for i,v in rows.items() if v[1]['status']=='error'}
 assert len(good)==1775 and set(bad)=={1770}
 assert 'No simple Standard response for blockers' in bad[1770][1]['error']
 failures={str(f):sha(f) for f in base.rglob('*failure.json')}
 assert len(failures)==3
 control.mkdir();(control/'ops').mkdir();selected.mkdir();(selected/'teacher-games').mkdir()
 shutil.copytree(old['project'],project,symlinks=True)
 for name,data in p['source'].items():
  assert name in ('src/patchwork_automaton/baselines/hartford.py','tests/test_hartford_baselines.py')
  (project/name).write_bytes(base64.b64decode(data))
 for name,data in p['operations'].items():
  with (control/'ops'/name).open('xb') as f:f.write(base64.b64decode(data))
 for i,(path,row) in good.items():
  assert sha(row['records_path'])==row['records_sha256']
  (selected/'teacher-games'/path.parent.name).symlink_to(path.parent,target_is_directory=True)
 write(control/'preservation.json',pins)
 amendment=dict(schema=1,name='mandatory-block-recovery-v1',reason='Teacher rejected every unfavorable Block when the engine required another blocker and omitted FinishBlockers; original engine behaved correctly.',original_guard=old['guard'],original_failure=bad[1770][0].as_posix(),original_failure_sha256=sha(bad[1770][0]),failed_id=1770,failed_seed=722611061770,original_successes=1775,reused_success_ids=sorted(good),selected_output=str(selected),source=str(project),source_change='Only add a legal fallback after the original teacher would raise UnsupportedInteraction for a blockers prompt; preserve every prior valid choice.',protocol_unchanged=True,original_accepted_plumbing_reused=True,resolved_failures=failures,validation='Focused tests plus exact failed-seed original/fixed choice and saved-prefix comparison, then adopt repaired outcome without replay.')
 write(control/'amendment.json',amendment)
 x=dict(old);env=dict(old['environment']);env['PYTHONPATH']=':'.join(str(project/v) for v in ('src','tests',''))
 x.update(status='prepared',project=str(project),environment=env,guard=str(base/'guard-mandatory-block-v2'),session='hartford-imitation-block-recovery-20261106',launcher=str(control/'launcher.sh'),remote_launch=str(control/'launch.json'),results_directory=str(selected),results_audit=str(base/'results-recovery-audit.json'),resolved_failures=failures,expected_phase_count=6,phase_directory=str(control),failure_path=str(control/'failure.json'),preservation_audit=str(control/'preservation-audit.json'))
 x['recovery']=dict(control=str(control),selected_output=str(selected),original_output=str(base/'results-v1'),original_project=old['project'],failed_id=1770,preserved_manifest=str(control/'preservation.json'),preserved_sha256=sha(control/'preservation.json'),amendment=str(control/'amendment.json'),amendment_sha256=sha(control/'amendment.json'))
 x['preservation_manifest']=str(control/'preservation.json');x['preservation_sha256']=sha(control/'preservation.json');x['preserved_files']=len(pins)
 python=old['remote']['venv_python'];driver=str(project/'examples/verify_hartford_imitation.py')
 common=[python,'-u',driver,'--output',str(selected),'--parent',str(base/'inputs/parent/policy.keras'),'--parent-sha256',old['parent_policy_sha256'],'--games','2000','--epochs','5','--batch','512','--learning-rate','0.0003','--seed','722611060000','--eval-seed','732611060000','--workers','48','--eval-games','400']
 x['phases']=[dict(name='focused-tests',command=[python,'-m','unittest','test_hartford_baselines','test_standard_baselines.StandardBaselineIntentTests','test_hartford_imitation_verification'],timeout_seconds=600),dict(name='validate-failed-state',command=[python,'-u',str(control/'ops/validate_failed_state.py'),'--launch',x['remote_launch']],timeout_seconds=120)]
 for phase in ('collect','train','evaluate'):x['phases'].append(dict(name='results-recovery-v1-'+phase,command=common+['--phase',phase],timeout_seconds=1800 if phase=='train' else 3600))
 x['phases'].append(dict(name='semantic-audit',command=[python,'-u',str(control/'ops/audit_results.py'),'--launch',x['remote_launch']],timeout_seconds=1800))
 write(control/'command.json',[python,'-u',str(control/'ops/recovery_run.py'),'--launch',x['remote_launch']])
 guard=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',x['guard'],'--command',str(control/'command.json'),'--cwd',str(project),'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
 script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(guard)+' > '+shlex.quote(str(control/'supervisor.log'))+' 2>&1\n'
 with Path(x['launcher']).open('x') as f:f.write(script)
 x['guard_command']=guard
 x['source_hashes']={str(f):sha(f) for f in project.rglob('*') if f.is_file()}
 x['operation_hashes']=dict(x['source_hashes']);x['operation_hashes'].update({str(f):sha(f) for f in list((control/'ops').iterdir())+[control/'amendment.json',control/'command.json',Path(x['launcher'])]})
 write(control/'launch.json',x)
 print(json.dumps(x))
'''

START = r'''
import fcntl,hashlib,json,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
x=json.load(sys.stdin);base=Path(x['output']);control=Path(x['recovery']['control'])
with (base/'run.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert json.loads(Path(x['remote_launch']).read_text())==x
 assert not Path(x['guard']).exists() and not (control/'start-receipt.json').exists()
 assert shutil.disk_usage(base).free>=32*2**30
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=path.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(v.endswith(('/verify_hartford_imitation.py','/run_verification.py','/recovery_run.py','/validate_failed_state.py')) for v in a[1:])
 for name,digest in x['operation_hashes'].items():
  with Path(name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
 # Release admission's run lock before the guarded child acquires it.
 fcntl.flock(lock,fcntl.LOCK_UN)
 subprocess.run(['tmux','new-session','-d','-s',x['session'],shlex.join(['/bin/bash',x['launcher']])],check=True)
 r=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),session=x['session'])
 with (control/'start-receipt.json').open('x') as f:json.dump(r,f,indent=2)
 print(json.dumps(r))
'''


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('stage','start'))
    args=parser.parse_args()
    if args.action=='stage':
        old=json.loads((ROOT/'launch.json').read_text())
        assert 'recovery' not in old
        source=('src/patchwork_automaton/baselines/hartford.py','tests/test_hartford_baselines.py')
        operations=('recovery_run.py','validate_failed_state.py','audit_results.py')
        payload=dict(launch=old,source={f:base64.b64encode((REPO/f).read_bytes()).decode() for f in source},operations={f:base64.b64encode((HERE/f).read_bytes()).decode() for f in operations})
        x=manage.remote(STAGE,payload,1800)
        with (HERE/'original-local-launch.json').open('x') as f:json.dump(old,f,indent=2,sort_keys=True);f.write('\n')
        (ROOT/'launch.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
        print(json.dumps(dict(status=x['status'],preserved_files=x['preserved_files'],recovery=x['recovery']),indent=2))
    else:
        x=json.loads((ROOT/'launch.json').read_text());r=manage.remote(START,x)
        with (HERE/'start-receipt.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
        print(json.dumps(r,indent=2))


if __name__=='__main__':main()
