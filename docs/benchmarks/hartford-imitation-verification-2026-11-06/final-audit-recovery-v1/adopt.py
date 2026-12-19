"""Run only a corrected read-only final audit; preserve all finished work."""
import argparse
import base64
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location('imitation_manage', ROOT / 'manage.py')
manage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manage)
spec = importlib.util.spec_from_file_location('block_adopt', ROOT / 'mandatory-block-recovery-v1/adopt.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

STAGE = r'''
import base64,fcntl,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['launch'];base=Path(old['output']);control=base/'final-audit-recovery-v1';selected=Path(old['results_directory']);project=Path(old['project'])
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
with (base/'run.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 guard=json.loads((Path(old['guard'])/'guard-status.json').read_text())
 assert guard['status']=='exited' and guard['guard_exit_code']==1 and guard['child_exit_code']==1
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=f.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(v.endswith(('/verify_hartford_imitation.py','/recovery_run.py','/audit_results.py')) for v in a[1:]),str(f)
 assert not control.exists() and not (base/'guard-final-audit-v4').exists()
 assert shutil.disk_usage(base).free>=32*2**30
 assert json.loads((selected/'training-complete.json').read_text())['fixed_final_epoch']==5
 for stage in ('initial','final'):
  folder=selected/('evaluation-'+stage)
  assert len(list((folder/'outcomes').glob('game-*.json')))==400
  assert len(list((folder/'handoffs').glob('game-*.json')))==400
 assert sha(old['preservation_manifest'])==old['preservation_sha256']
 pins=json.loads(Path(old['preservation_manifest']).read_text());pins.update(old['operation_hashes'])
 for name,digest in pins.items():assert sha(name)==digest,name
 pins.update({str(f):sha(f) for f in base.rglob('*') if f.is_file()})
 control.mkdir();(control/'ops').mkdir()
 for name,data in p['operations'].items():
  with (control/'ops'/name).open('xb') as f:f.write(base64.b64decode(data))
 write(control/'preservation.json',pins)
 amendment=dict(schema=1,name='canonical-cpu-device-audit-recovery-v1',reason="The inference API records canonical '/CPU:0'; the final verifier incorrectly required the input alias 'cpu'. All four evaluations recorded CPU placement, version zero and two replicas. Correct only the verifier and require CPU placement for each replica.",old_guard=old['guard'],old_guard_sha256=sha(Path(old['guard'])/'guard-status.json'),original_failure=old['failure_path'],original_failure_sha256=sha(old['failure_path']),selected_output=str(selected),gameplay_source_unchanged=str(project),new_games=0,new_training_updates=0,successful_games_replayed=0,completed_training_epochs=5,completed_evaluation_games=800,protocol_unchanged=True,validation='Focused positive and negative inference telemetry checks followed by the complete read-only semantic and preservation audit.',previous_recovery=old['recovery'])
 write(control/'amendment.json',amendment)
 x=dict(old)
 x.update(status='prepared',guard=str(base/'guard-final-audit-v4'),session='hartford-imitation-final-audit-20261106',launcher=str(control/'launcher.sh'),remote_launch=str(control/'launch.json'),results_audit=str(base/'results-final-audit-v1.json'),phase_directory=str(control),failure_path=str(control/'failure.json'),preservation_audit=str(control/'preservation-audit.json'),streaming_input_control=old['recovery']['control'])
 x['previous_recoveries']=old.get('previous_recoveries',[])+[old['recovery']]
 x['recovery']=dict(control=str(control),selected_output=str(selected),original_output=str(selected),original_project=str(project),preserved_manifest=str(control/'preservation.json'),preserved_sha256=sha(control/'preservation.json'),amendment=str(control/'amendment.json'),amendment_sha256=sha(control/'amendment.json'))
 x['resolved_failures']=dict(old['resolved_failures']);x['resolved_failures'][old['failure_path']]=sha(old['failure_path'])
 x['preservation_manifest']=str(control/'preservation.json');x['preservation_sha256']=sha(control/'preservation.json');x['preserved_files']=len(pins)
 python=old['remote']['venv_python']
 x['phases']=[dict(name='focused-audit-regressions',command=[python,'-m','unittest','discover','-s',str(control/'ops'),'-p','test_audit_results.py'],timeout_seconds=300),dict(name='semantic-audit',command=[python,'-u',str(control/'ops/audit_results.py'),'--launch',x['remote_launch']],timeout_seconds=1800)]
 x['expected_phase_count']=len(x['phases'])
 write(control/'command.json',[python,'-u',str(control/'ops/recovery_run.py'),'--launch',x['remote_launch']])
 argv=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',x['guard'],'--command',str(control/'command.json'),'--cwd',str(project),'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
 script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in old['environment'].items()])+'\nexec '+shlex.join(argv)+' > '+shlex.quote(str(control/'supervisor.log'))+' 2>&1\n'
 with Path(x['launcher']).open('x') as f:f.write(script)
 x['guard_command']=argv
 x['operation_hashes']=dict(old['operation_hashes']);x['operation_hashes'].update({str(f):sha(f) for f in list((control/'ops').iterdir())+[control/'amendment.json',control/'command.json',Path(x['launcher'])]})
 x['extra_evidence']=old['extra_evidence']+[str(control/'amendment.json'),str(Path(old['guard'])/'guard-status.json'),str(Path(old['guard'])/'runner.log')]
 write(control/'launch.json',x)
 print(json.dumps(x))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('stage', 'start'))
    args = parser.parse_args()
    if args.action == 'stage':
        old = json.loads((ROOT / 'launch.json').read_text())
        assert old['recovery']['control'].endswith('/streaming-input-recovery-v1')
        operations = {name: base64.b64encode((HERE / name).read_bytes()).decode()
                      for name in ('audit_results.py', 'test_audit_results.py')}
        operations['recovery_run.py'] = base64.b64encode((ROOT / 'mandatory-block-recovery-v1/recovery_run.py').read_bytes()).decode()
        result = manage.remote(STAGE, dict(launch=old, operations=operations), 1800)
        with (HERE / 'original-local-launch.json').open('x') as stream:
            json.dump(old, stream, indent=2, sort_keys=True)
            stream.write('\n')
        (ROOT / 'launch.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps(dict(status=result['status'], preserved_files=result['preserved_files'], recovery=result['recovery']), indent=2))
    else:
        launch = json.loads((ROOT / 'launch.json').read_text())
        assert launch['recovery']['control'].endswith('/final-audit-recovery-v1')
        result = manage.remote(previous.START, launch)
        with (HERE / 'start-receipt.json').open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
