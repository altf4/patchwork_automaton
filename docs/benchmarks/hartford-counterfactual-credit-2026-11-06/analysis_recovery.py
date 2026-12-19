"""Stage a validated analysis-export repair without collecting games or fitting."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

from manage import HERE, remote

NAME = 'analysis-json-serialization-recovery-v1'
FILES = ('collect.py','test_collect.py','learn.py','test_learn.py','test_protocol.py',
         'report.py','protocol.md','run_diagnostic.py','audit.py','manage.py',
         'recovery.py','relay_recovery.py','analysis_recovery.py',
         'test_analysis_recovery_paths.py','review-design.json','review-operations.json',
         'review-relay.json','review-analysis-serialization.json')
UNCHANGED = ('collect.py','test_collect.py','test_protocol.py','report.py','protocol.md',
             'run_diagnostic.py','recovery.py','relay_recovery.py')

STAGE = r'''
import base64,fcntl,hashlib,json,os,re,shlex,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
p=json.load(sys.stdin);old=p['old'];base=Path(old['output']);project=Path(old['project'])
sys.dont_write_bytecode=True
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 body=json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n'
 with Path(path).open('x') as f:f.write(body);f.flush();os.fsync(f.fileno())
def verify(pins):
 for path,h in pins.items():assert sha(path)==h,path
assert not old.get('analysis_recovery'),'Analysis repair already adopted'
assert read(old['remote_launch'])==old,'Authoritative launch changed'
recovery=base/p['name'];ops=base/'ops-analysis-v4';control=base/'launch-analysis-v4'
spec_path=base/'spec-analysis-v4.json';result_dir=base/'results-analysis-v4'
for path in (recovery,ops,control,spec_path,result_dir,base/'guard-analysis-v4',base/'failure-analysis-v4.json',base/'start-receipt-analysis-v4.json',base/'result-audit.json',base/'preservation-audit.json'):
 assert not path.exists(),str(path)+' already exists; do not repeat staging'
locks=[]
with (base/'run.lock').open('a') as owned,(base/'admission.lock').open('a') as admission:
 fcntl.flock(owned,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  for name in old['read_locks']:
   f=open(name,'r');fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);locks.append(f)
  guard_path=Path(old['guard'])/'guard-status.json';guard=read(guard_path)
  assert guard['status']=='exited' and guard['guard_exit_code']==guard['child_exit_code']==1,guard
  failure_path=Path(old['failure_path']);failure=read(failure_path)
  assert failure['phase']=='analyze' and failure['preservation']['unchanged']
  log=Path(old['guard'])/'runner.log';log_text=log.read_text(errors='replace')
  assert 'TypeError: Object of type int64 is not JSON serializable' in log_text
  learning=Path(old['result_path']).parent;partial=Path(old['result_path'])
  assert partial.is_file() and partial.stat().st_size>0
  try:read(partial)
  except json.JSONDecodeError:pass
  else:raise AssertionError('Original result is complete; do not replace it')
  receipts=sorted(Path(old['control']).glob('phase-*.json'))
  assert [read(f)['name'] for f in receipts]==['focused-tests','acceptance','collect','prepare','fit-anchor','fit-counterfactual']
  assert all(read(f)['status']=='complete' for f in receipts)
  old_spec=read(old['spec']);dataset=read(old_spec['dataset'])
  assert len(dataset['roots'])==200
  successful=[r for r in dataset['roots'] if r['status']=='selected']
  total=sum(len(r['outcomes'][b]) for r in successful for b in ('discovery','validation'))
  assert len(successful)==190 and total==17088
  for name in ('anchor','counterfactual'):
   fit=read(learning/'branches'/name/'fit.json')
   assert fit['passed'] and fit['actor_steps']==60 and fit['epochs']==20 and fit['critic_exact']
   verify(fit['final_artifacts']);verify(fit['training_input_hashes'])
  for proc in Path('/proc').glob('[0-9]*/cmdline'):
   try:
    args=proc.read_bytes().decode(errors='replace').split(chr(0));stat=(proc.parent/'stat').read_text().rsplit(')',1)[1].split()
   except (OSError,IndexError):continue
   assert not any(a.startswith(str(base)+'/') for a in args[1:]) and int(stat[2])!=guard['process_group'],str(proc)
  assert shutil.disk_usage(base).free>=32*2**30
  assert sha(old['preservation_manifest'])==old['preservation_sha256']
  verify(read(old['preservation_manifest']));verify(old['operation_hashes']);verify(old_spec['protected_files'])
  original={str(f):sha(f) for f in base.rglob('*') if f.is_file()}
  recovery.mkdir();archive=recovery/'original-tree';archive.mkdir()
  resources=Path(old['guard'])/'host-memory-samples.jsonl'
  critical=[Path(old['remote_launch']),failure_path,partial,guard_path,log,resources,Path(old['spec'])]+receipts
  critical+=list(Path(old['environment']['PYTHONPATH'].split(':')[0]).iterdir())
  archived={}
  for source in dict.fromkeys(critical):
   if not source.is_file():continue
   target=archive/source.relative_to(base);target.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(source,target);assert sha(target)==original[str(source)];archived[str(target)]=sha(target)
  inventory=recovery/'original-file-inventory.json'
  retained={k:v for k,v in original.items() if k!=old['remote_launch']}
  write(inventory,dict(original_files=original,retained_files=retained,archived_files=archived,
   allowed_authoritative_replacement=old['remote_launch'],original_launch_archive=str(archive/'launch.json')))
  ops.mkdir();control.mkdir();result_dir.mkdir()
  for name,encoded in p['files'].items():
   with (ops/name).open('xb') as f:f.write(base64.b64decode(encoded))
   assert sha(ops/name)==p['file_hashes'][name]
  for name in p['unchanged']:
   assert sha(ops/name)==sha(Path(old['environment']['PYTHONPATH'].split(':')[0])/name),name
  env=dict(old['environment']);env['PYTHONPATH']=':'.join(map(str,[ops,project/'src',project/'tests',project]))
  python=old['remote']['venv_python'];command=[python,'-m','unittest','discover','-s',str(ops),'-t',str(ops),'-p','test_*.py','-v']
  tested=subprocess.run(command,cwd=ops,env=dict(os.environ,**env),capture_output=True,text=True,timeout=600)
  for name,body in [('focused-tests.stdout.log',tested.stdout),('focused-tests.stderr.log',tested.stderr)]:
   with (recovery/name).open('x') as f:f.write(body)
  counts=re.findall(r'Ran (\d+) tests? in ',tested.stderr)
  passed=(tested.returncode==0 and counts==[str(p['expected_tests'])] and re.search(r'\nOK\s*$',tested.stderr) is not None)
  test_result=recovery/'focused-tests.json'
  write(test_result,dict(status='passed' if passed else 'failed',returncode=tested.returncode,tests=int(counts[-1]) if counts else None,
   expected_tests=p['expected_tests'],command=command,cwd=str(ops),pythonpath=env['PYTHONPATH'],new_games=0,model_updates=0,
   log_hashes={str(recovery/n):sha(recovery/n) for n in ('focused-tests.stdout.log','focused-tests.stderr.log')}))
  assert passed,'Focused validation failed; preserve and stop'
  verify(original);verify(archived)
  protected=dict(old_spec['protected_files']);protected.update({str(f):sha(f) for f in ops.iterdir() if f.is_file()})
  spec=dict(old_spec,protected_files=protected);write(spec_path,spec)
  result_path=result_dir/'result.json'
  phases=[dict(name='focused-tests',command=command,timeout_seconds=600),
   dict(name='analyze',command=[python,'-u',str(ops/'learn.py'),'--spec',str(spec_path),'--output',str(learning),
    '--phase','analyze','--result-output',str(result_path)],timeout_seconds=1800)]
  amendment=recovery/'amendment.json'
  record=dict(schema=1,name=p['name'],status='validated_before_analysis_resume',created_at=datetime.now(timezone.utc).isoformat(),
   cause='Two analysis action-gap counts summed NumPy booleans into numpy.int64; strict JSON export failed after collection and both actor fits completed',
   correction='Native integer diagnostic counts, strict complete serialization before exclusive publication, and a distinct analysis-only result destination; retain original games, fits and partial export',
   resolved_failure_path=str(failure_path),resolved_failure_sha256=sha(failure_path),original_guard_status=str(guard_path),original_guard_status_sha256=sha(guard_path),
   original_partial_result=str(partial),original_partial_result_sha256=sha(partial),original_launch_archive=str(archive/'launch.json'),original_launch_sha256=sha(archive/'launch.json'),
   original_inventory=str(inventory),original_inventory_sha256=sha(inventory),original_file_count=len(original),
   preserved_original_files={**retained,**archived},historical_completed_phases={str(f):sha(f) for f in receipts},
   original_learning_output=str(learning),original_dataset=old_spec['dataset'],original_dataset_sha256=sha(old_spec['dataset']),
   selected_roots=190,continuations=17088,completed_fits=2,actor_steps_per_fit=60,
   new_games=0,new_training_updates=0,successful_identity_replays=0,protocol_and_budgets_unchanged=True,
   unchanged_operation_sha256={name:sha(ops/name) for name in p['unchanged']},
   new_operation_sha256={str(f):sha(f) for f in ops.iterdir() if f.is_file()},
   focused_test_result=str(test_result),focused_test_result_sha256=sha(test_result),focused_test_log_hashes=read(test_result)['log_hashes'],
   new_result=str(result_path),new_guard=str(base/'guard-analysis-v4'),new_control=str(control))
  write(amendment,record)
  pins=read(old['preservation_manifest']);pins.update(old['operation_hashes']);pins.update(retained);pins.update(archived)
  pins.update({str(f):sha(f) for f in (inventory,amendment,test_result)});pins.update(read(test_result)['log_hashes'])
  manifest=recovery/'preservation-manifest.json';write(manifest,pins)
  recovery_record=dict(name=p['name'],amendment=str(amendment),amendment_sha256=sha(amendment),
   resolved_failure_path=str(failure_path),resolved_failure_sha256=sha(failure_path),original_guard=str(Path(old['guard'])),
   original_guard_status=str(guard_path),original_guard_status_sha256=sha(guard_path),
   original_launch_archive=str(archive/'launch.json'),original_launch_sha256=sha(archive/'launch.json'),
   original_inventory=str(inventory),original_inventory_sha256=sha(inventory),test_result=str(test_result),test_result_sha256=sha(test_result),
   tests_passed=p['expected_tests'],new_games=0,model_updates=0,
   failed_attempt_files={str(partial):sha(partial),str(log):sha(log),str(resources):sha(resources)},historical_completed_phases={str(f):sha(f) for f in receipts})
  route=dict(old['remote'],environment_overrides=env,working_directory=str(project))
  launch=dict(old,status='prepared',environment=env,remote=route,phases=phases,control=str(control),
   failure_path=str(base/'failure-analysis-v4.json'),spec=str(spec_path),guard=str(base/'guard-analysis-v4'),
   start_receipt=str(base/'start-receipt-analysis-v4.json'),session='hartford-counterfactual-analysis-20261106',
   launcher=str(control/'launcher.sh'),learning_output=str(learning),result_path=str(result_path),
   preservation_manifest=str(manifest),preservation_sha256=sha(manifest),preserved_files=len(pins),analysis_recovery=recovery_record)
  write(control/'command.json',[python,'-u',str(ops/'run_diagnostic.py'),'--launch',launch['remote_launch']])
  argv=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',launch['guard'],'--command',str(control/'command.json'),'--cwd',str(project),
   '--min-available-mib','1536','--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
  launch['guard_command']=argv
  script='#!/bin/bash\nset -euo pipefail\nsource '+shlex.quote(route['environment_source'])+'\nexport '+shlex.join([k+'='+str(v) for k,v in env.items()])+'\nexec '+shlex.join(argv)+' > '+shlex.quote(str(control/'supervisor.log'))+' 2>&1\n'
  with Path(launch['launcher']).open('x') as f:f.write(script)
  launch['operation_hashes']={str(f):sha(f) for f in list(ops.iterdir())+[spec_path,control/'command.json',Path(launch['launcher']),amendment,test_result,inventory] if f.is_file()}
  verify(original);verify(archived);verify(pins);verify(launch['operation_hashes'])
  write(control/'frozen-launch.json',launch)
  replacement=base/'launch-analysis-v4.pending.json';write(replacement,launch);os.replace(replacement,Path(old['remote_launch']))
  fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY)
  try:os.fsync(fd)
  finally:os.close(fd)
  verify(retained);verify(archived);verify(pins)
  assert read(old['remote_launch'])==launch
  print(json.dumps(launch))
 finally:
  for f in locks:f.close()
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('stage',));parser.add_argument('--expected-tests',type=int,required=True)
    args=parser.parse_args();assert args.expected_tests>48
    launch_path=HERE/'launch.json';old_bytes=launch_path.read_bytes();old=json.loads(old_bytes)
    assert not old.get('analysis_recovery'),'Already adopted'
    local=HERE/NAME;local.mkdir(exist_ok=True)
    with (local/'staging-attempt.json').open('x') as f:
        json.dump(dict(original_launch_sha256=hashlib.sha256(old_bytes).hexdigest(),expected_tests=args.expected_tests),f,indent=2);f.write('\n')
    for name in ('launch.json','latest-status.json',Path(old['start_receipt']).name):
        path=HERE/name
        if path.exists():
            with (local/('original-'+name)).open('xb') as f:f.write(path.read_bytes())
    files={name:(HERE/name).read_bytes() for name in FILES}
    payload=dict(old=old,name=NAME,unchanged=UNCHANGED,expected_tests=args.expected_tests,
        files={n:base64.b64encode(b).decode() for n,b in files.items()},file_hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
    try:result=remote(STAGE,payload,1800)
    except BaseException as error:
        with (local/'staging-error.json').open('x') as f:json.dump(dict(error=repr(error)),f,indent=2)
        raise
    with (local/'validated-launch.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    assert launch_path.read_bytes()==old_bytes,'Local launch changed during staging'
    pending=HERE/'launch-analysis-v4.pending.json'
    with pending.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(pending,launch_path)
    print(json.dumps({k:result[k] for k in ('status','guard','control','learning_output','result_path','analysis_recovery')},indent=2))

if __name__=='__main__':main()
