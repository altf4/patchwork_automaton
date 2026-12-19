"""Admit streaming preparation while retaining every completed demonstration."""
import argparse
import base64
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT.parents[2]
spec=importlib.util.spec_from_file_location('imitation_manage',ROOT/'manage.py')
manage=importlib.util.module_from_spec(spec);spec.loader.exec_module(manage)
previous_spec=importlib.util.spec_from_file_location('block_adopt',ROOT/'mandatory-block-recovery-v1/adopt.py')
previous=importlib.util.module_from_spec(previous_spec);previous_spec.loader.exec_module(previous)

STAGE=r'''
import base64,fcntl,hashlib,json,shlex,shutil,sys
from pathlib import Path
p=json.load(sys.stdin);old=p['launch'];base=Path(old['output']);control=base/'streaming-input-recovery-v1';project=base/'project-v3';selected=base/'results-streaming-v1';old_results=Path(old['results_directory'])
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
with (base/'run.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 guard=json.loads((Path(old['guard'])/'guard-status.json').read_text())
 assert guard['status']=='stopped' and guard['guard_exit_code']==75 and guard['reason']=='low_memory'
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=f.read_bytes().decode(errors='replace').split(chr(0))
  except OSError:continue
  assert not any(v.endswith(('/verify_hartford_imitation.py','/recovery_run.py')) for v in a[1:]),str(f)
 assert not control.exists() and not project.exists() and not selected.exists()
 assert shutil.disk_usage(base).free>=32*2**30
 assert not (old_results/'training-started.json').exists() and not (old_results/'training-complete.json').exists()
 dataset=json.loads((old_results/'dataset.json').read_text());assert len(dataset['games'])==2000
 assert sha(old['preservation_manifest'])==old['preservation_sha256']
 pins=json.loads(Path(old['preservation_manifest']).read_text());pins.update(old['operation_hashes'])
 for name,digest in pins.items():assert sha(name)==digest,name
 pins.update({str(f):sha(f) for f in base.rglob('*') if f.is_file()})
 control.mkdir();(control/'ops').mkdir();selected.mkdir()
 shutil.copytree(old['project'],project,symlinks=True)
 for name,data in p['source'].items():
  assert name in ('examples/verify_hartford_imitation.py','tests/test_hartford_imitation_verification.py')
  (project/name).write_bytes(base64.b64decode(data))
 for name,data in p['operations'].items():
  with (control/'ops'/name).open('xb') as f:f.write(base64.b64decode(data))
 for name in ('dataset.json','teacher-schedule.json','teacher-games'):
  (selected/name).symlink_to(old_results/name,target_is_directory=name=='teacher-games')
 write(control/'preservation.json',pins)
 amendment=dict(schema=1,name='streaming-input-recovery-v1',reason='Eager host loading expanded 661300 saved decisions (17651345222 record bytes) before packing, exhausting RAM. Preparation now streams the same ordered records into the existing interned PackedBuilder.',old_guard=old['guard'],old_guard_sha256=sha(Path(old['guard'])/'guard-status.json'),old_results=str(old_results),selected_output=str(selected),original_games=2000,successful_games_replayed=0,main_updates_before_stop=0,protocol_unchanged=True,encoded_input_budget_bytes=2**30,packing_virtual_memory_soft_ceiling_bytes=8*2**30,additional_limit_scope='CPU preparation only; restore previous soft limit before TensorFlow initialization',source=str(project),validation='Focused exact-array regressions, all retained acceptance inputs compared with the original packer, and bounded full-data zero-update admission before fitting',prior_recovery=old['recovery'],manual_intervention=p['memory_evidence'])
 write(control/'amendment.json',amendment)
 x=dict(old);env=dict(old['environment']);env['PYTHONPATH']=':'.join(str(project/v) for v in ('src','tests',''))
 x.update(status='prepared',project=str(project),environment=env,guard=str(base/'guard-streaming-v3'),session='hartford-imitation-streaming-20261106',launcher=str(control/'launcher.sh'),remote_launch=str(control/'launch.json'),results_directory=str(selected),results_audit=str(base/'results-streaming-audit.json'),expected_phase_count=7,phase_directory=str(control),failure_path=str(control/'failure.json'),preservation_audit=str(control/'preservation-audit.json'))
 x['previous_recoveries']=[old['recovery']]
 x['recovery']=dict(control=str(control),selected_output=str(selected),original_output=str(old_results),original_project=old['project'],preserved_manifest=str(control/'preservation.json'),preserved_sha256=sha(control/'preservation.json'),amendment=str(control/'amendment.json'),amendment_sha256=sha(control/'amendment.json'))
 x['preservation_manifest']=str(control/'preservation.json');x['preservation_sha256']=sha(control/'preservation.json');x['preserved_files']=len(pins)
 python=old['remote']['venv_python'];driver=str(project/'examples/verify_hartford_imitation.py')
 common=[python,'-u',driver,'--output',str(selected),'--parent',str(base/'inputs/parent/policy.keras'),'--parent-sha256',old['parent_policy_sha256'],'--games','2000','--epochs','5','--batch','512','--learning-rate','0.0003','--seed','722611060000','--eval-seed','732611060000','--workers','48','--eval-games','400']
 x['phases']=[dict(name='focused-tests',command=[python,'-m','unittest','test_hartford_baselines','test_standard_baselines.StandardBaselineIntentTests','test_hartford_imitation_verification'],timeout_seconds=600),dict(name='retained-input-packing-parity',command=[python,'-u',str(control/'ops/packing_validation.py'),'--launch',x['remote_launch']],timeout_seconds=600)]
 for phase in ('admit','train','evaluate'):x['phases'].append(dict(name='results-streaming-v1-'+phase,command=common+['--phase',phase],timeout_seconds=1800 if phase!='evaluate' else 3600))
 x['phases'].append(dict(name='semantic-audit',command=[python,'-u',str(control/'ops/audit_results.py'),'--launch',x['remote_launch']],timeout_seconds=1800))
 x['expected_phase_count']=len(x['phases'])
 write(control/'command.json',[python,'-u',str(control/'ops/recovery_run.py'),'--launch',x['remote_launch']])
 guard_argv=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',x['guard'],'--command',str(control/'command.json'),'--cwd',str(project),'--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
 script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(old['remote']['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(guard_argv)+' > '+shlex.quote(str(control/'supervisor.log'))+' 2>&1\n'
 with Path(x['launcher']).open('x') as f:f.write(script)
 x['guard_command']=guard_argv;x['source_hashes']={str(f):sha(f) for f in project.rglob('*') if f.is_file()}
 x['operation_hashes']=dict(x['source_hashes']);x['operation_hashes'].update({str(f):sha(f) for f in list((control/'ops').iterdir())+[control/'amendment.json',control/'command.json',Path(x['launcher'])]})
 x['extra_evidence']=[str(control/'amendment.json'),str(control/'packing-validation.json'),old['recovery']['amendment'],str(Path(old['recovery']['control'])/'failed-state-validation.json'),str(Path(old['recovery']['control'])/'failed-blocker-state.json')]
 write(control/'launch.json',x)
 print(json.dumps(x))
'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('stage','start'));args=parser.parse_args()
    if args.action=='stage':
        old=json.loads((ROOT/'launch.json').read_text());assert old['project'].endswith('/project-v2')
        source=('examples/verify_hartford_imitation.py','tests/test_hartford_imitation_verification.py')
        files={f:base64.b64encode((HERE/f).read_bytes()).decode() for f in ('audit_results.py','packing_validation.py')}
        files['recovery_run.py']=base64.b64encode((ROOT/'mandatory-block-recovery-v1/recovery_run.py').read_bytes()).decode()
        payload=dict(launch=old,source={f:base64.b64encode((REPO/f).read_bytes()).decode() for f in source},operations=files,memory_evidence=json.loads((HERE/'memory-failure-evidence.json').read_text()))
        x=manage.remote(STAGE,payload,1800)
        with (HERE/'original-local-launch.json').open('x') as f:json.dump(old,f,indent=2,sort_keys=True);f.write('\n')
        (ROOT/'launch.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
        print(json.dumps(dict(status=x['status'],preserved_files=x['preserved_files'],recovery=x['recovery']),indent=2))
    else:
        x=json.loads((ROOT/'launch.json').read_text());r=manage.remote(previous.START,x)
        with (HERE/'start-receipt.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
        print(json.dumps(r,indent=2))


if __name__=='__main__':main()
