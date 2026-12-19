"""Publish a validated full attention rerun and its guarded launcher, then start once."""
import base64
import json
from pathlib import Path
from batched_redo import HERE, ROOT, remote

PUBLISH=r'''
with ExitStack() as locks:
 handles=[]
 for path in [base/'launch-admission.lock',base/'orchestrator.lock',*[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
  f=locks.enter_context(path.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
 no_owned()
 if read(old['remote_launch'])!=old:raise ValueError('Authoritative launch changed under lock')
 candidate=read(archive/'candidate-source.json')
 pins_check({str(project/k):v for k,v in candidate['files'].items()})
 benchmark=archive/'benchmark-v2';bench=read(benchmark/'result.json');bench_guard=read(archive/'benchmark-guard-v2/guard-status.json')
 if bench.get('passed') is not True or bench.get('numerical_equivalence_passed') is not True or bench_guard.get('guard_exit_code')!=0:raise ValueError('Guarded benchmark has not passed')
 schedule_proof_path=archive/'benchmark-schedule-proof-v2.json'
 schedule_proof=read(schedule_proof_path)
 if schedule_proof.get('passed') is not True:raise ValueError('Original-driver schedule/input proof has not passed')
 if set(bench['full_update'])!={'reference','candidate'}:raise ValueError('Need both complete ephemeral updates')
 expected_npz={f'batch-{i}.npz' for i in range(3)}|{'one-step.npz'}|{f'synthetic-{i}.npz' for i in range(5)}
 for variant in ('reference','candidate'):
  src=archive/'benchmark-v1'/(variant+'-compare');dst=benchmark/(variant+'-compare')
  if {f.name for f in src.glob('*.npz')}!=expected_npz:raise ValueError('Incomplete comparison evidence')
  maps=[{str(f.relative_to(root)):sha(f) for f in root.rglob('*') if f.is_file()} for root in (src,dst)]
  if maps[0]!=maps[1]:raise ValueError('Reused comparison evidence changed')
 reference,candidate_update=(bench['full_update'][k] for k in ('reference','candidate'))
 if reference['input_samples']!=candidate_update['input_samples'] or reference['initial_state']!=candidate_update['initial_state']:raise ValueError('Benchmark full update inputs/state differ')
 equal_work=('samples','accepted_steps','critic_steps','optimizer_steps','critic_optimizer_steps','rejected_epochs','early_stop','value_step_limit_reached')
 for key in equal_work:
  if key not in reference['update'] or reference['update'][key]!=candidate_update['update'].get(key):raise ValueError('Benchmark work differs: '+key)
 if reference['update']['pipeline']['timing']['measurement_scans']!=candidate_update['update']['pipeline']['timing']['measurement_scans']:raise ValueError('Measurement scans differ')
 for category in ('implementations','cpu_implementations'):
  for result in bench[category].values():pins_check(result['artifact_hashes_before_and_after'])
 for variant,v in bench['full_update'].items():
  if not v['passed'] or v['input_games']!=800 or v['production_updates']!=0 or v['new_games']!=0:raise ValueError('Invalid benchmark update')
  pins_check(v['artifact_hashes_before_and_after'])
 if bench['full_update']['candidate']['elapsed_seconds']>=bench['full_update']['reference']['elapsed_seconds']*.5:raise ValueError('Require at least2x measured full-update speedup before adoption')
 log=base64.b64decode(p['regression_log'],validate=True)
 if b'\nOK' not in log or b'Ran 40 tests' not in log:raise ValueError('Expected40 focused tests passing')
 (archive/'regression.log').write_bytes(log)
 allowed={'audit_training.py','evaluate.py','finalize.py','monitor.py','redo_suite.py'}
 if set(p['ops'])!=allowed:raise ValueError('Unexpected operations overlay')
 for name,data in p['ops'].items():
  path=project/'scripts/hartford-attention'/name
  if path.exists():path.unlink()
  path.write_bytes(base64.b64decode(data,validate=True));path.chmod(0o444)
 output=base/'attention-batched-v1';control=base/'run-batched-v1-launch';guard=base/'run-batched-v1-guard'
 if output.exists() or control.exists() or guard.exists():raise FileExistsError('Redo already staged; inspect rather than repeat')
 control.mkdir();output.mkdir();(output/'checkpoints').mkdir();(output/'run.lock').touch()
 new_lock=locks.enter_context((output/'run.lock').open('a'));fcntl.flock(new_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(new_lock)
 original=Path(old['arms']['attention']['output']);shutil.copytree(original/'checkpoints/round-0000',output/'checkpoints/round-0000')
 for filename in ('attention-transfer.json','fork-provenance.json'):
  shutil.copy2(original/filename,output/filename)
 write(output/'checkpoints/latest.json',dict(checkpoint='round-0000'))
 env=dict(old['environment']);env['PYTHONPATH']=f'{project}/src:{project}/tests:{project}'
 probe=r"""
import json,sys
from pathlib import Path
from patchwork_automaton.neural.devices import configure_runtime
configure_runtime('cpu',hide_gpu=True)
from examples.train_hartford_ppo import source_manifest,hartford_preflight,require_hartford_ready,checkpoint_hashes
from patchwork_automaton.rl.hartford_attention import prepare_checkpoint,audit_transfer
s=json.load(sys.stdin);output=Path(s['output']);config=s['config']
ready=hartford_preflight(playback='direct');require_hartford_ready(ready)
if ready!=s['readiness']:raise ValueError('Runtime readiness changed')
manifest=dict(config=config,pins=dict(source=source_manifest(),readiness=ready))
(output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
report=prepare_checkpoint(output,config)
if checkpoint_hashes(output/'checkpoints/round-0000')!=s['initial']:raise ValueError('Original CP0 bytes changed')
print(json.dumps(dict(transfer=audit_transfer(output/'checkpoints/round-0000',config),source=manifest['pins']['source'],report=report)))
"""
 proc=subprocess.run([old['remote']['venv_python'],'-c',probe],cwd=project,env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='-1')),input=json.dumps(dict(output=str(output),config=old['arms']['attention']['config'],initial=old['arms']['attention']['initial_checkpoint_hashes'],readiness=read(original/'manifest.json')['pins']['readiness'])),text=True,capture_output=True,timeout=180)
 (archive/'prepare-stdout.log').write_text(proc.stdout);(archive/'prepare-stderr.log').write_text(proc.stderr)
 if proc.returncode:raise RuntimeError('Fresh CP0 validation failed: '+proc.stderr)
 checked=json.loads(proc.stdout)
 original_source=read(original/'manifest.json')['pins']['source']
 changes={k for k in original_source.keys()|checked['source'].keys() if original_source.get(k)!=checked['source'].get(k)}
 if changes!={'src/patchwork_automaton/neural/compact_attention_model.py'}:raise ValueError('Unexpected gameplay-source changes '+str(changes))
 initial_audit=dict(old['arms']['attention']['initial_transfer_audit']);initial_audit['record']=str(output/'attention-transfer.json')
 if checked['transfer']!=initial_audit:raise ValueError('Original initialization or transfer changed')
 # Acceptance conversions are deterministic function-preserving transfers; keep
 # their evidence verbatim and let the normal driver validate them before use.
 shutil.copytree(original/'attention-opponents',output/'attention-opponents')
 validation=dict(schema=1,passed=True,numerical_equivalence_passed=True,focused_tests=40,
  regression_sha256=sha(archive/'regression.log'),benchmark=str(benchmark/'result.json'),benchmark_sha256=sha(benchmark/'result.json'),
  guard=str(archive/'benchmark-guard-v2'),guard_exit_code=0,model_sha256=candidate['model_sha256'],
  full_update_seconds={k:v['elapsed_seconds'] for k,v in bench['full_update'].items()},
  equal_work={k:reference['update'][k] for k in equal_work},
  comparison_evidence_reuse_byte_identical=True,
  full_update_speedup=bench['full_update']['reference']['elapsed_seconds']/bench['full_update']['candidate']['elapsed_seconds'],
  gpu_peak_bytes={k:v['gpu_memory']['peak'] for k,v in bench['full_update'].items()},
  numerical_verification_resolution=dict(path=str(archive/'benchmark-ops-v2/resolution-plan.json'),sha256=sha(archive/'benchmark-ops-v2/resolution-plan.json')),
  original_driver_schedule_proof=dict(path=str(schedule_proof_path),sha256=sha(schedule_proof_path)),
  production_games_generated=0,production_checkpoints_mutated=0,
  note='Execution-only numerical equivalence; same architecture and complete initial model/Adam/RNG; explicit user-authorized full rerun in new namespace')
 validation['verification_resolution']=bench.get('verification_resolution')
 validation['equivalence_path']=str(benchmark/'equivalence.json')
 validation['equivalence_sha256']=sha(benchmark/'equivalence.json')
 write(archive/'validation.json',validation)
 record=dict(schema=1,kind='batched-attention-full-redo-v1',user_authorized_full_redo=True,
  requested_change='Implement batched attention and redo attention half fully; completed control retained',
  recorded_at=datetime.now(timezone.utc).isoformat(),original_output=str(original),new_output=str(output),
  previous_launch=str(archive/'launch-before.json'),previous_launch_sha256=sha(archive/'launch-before.json'),
  original_source=old['project'],new_source=str(project),initial_checkpoint_hashes=old['arms']['attention']['initial_checkpoint_hashes'],
  preserved_files=preserved,validation=dict(path=str(archive/'validation.json'),sha256=sha(archive/'validation.json')),
  protocol_unchanged=True,same_collection_seeds=True,old_attempt_games_included=0,
  original_attempt_committed_games=read(original/'report.json')['completed_games'],control_retrained=False)
 write(archive/'amendment.json',record)
 launch=copy.deepcopy(old)
 launch.update(status='prepared_redo',project=str(project),environment=env,control=str(control),guard=str(guard),
  suite_progress=str(control/'suite-progress.json'),training_audit=str(base/'training-audit-batched-v1.json'),
  session='hartford-attention-batched-v1',launcher=str(control/'launch.sh'),
  attention_redo=dict(record=str(archive/'amendment.json'),sha256=sha(archive/'amendment.json')),
  orchestration_script=str(project/'scripts/hartford-attention/redo_suite.py'))
 launch['remote']=dict(old['remote'],working_directory=str(project),environment_overrides=env)
 launch['arms']['control']['source_project']=old['project']
 arm=launch['arms']['attention'];arm['source_project']=str(project);arm['output']=str(output)
 arm['command'][arm['command'].index('--output')+1]=str(output);arm['initial_transfer_audit']=checked['transfer']
 for name,panel in launch['evaluations'].items():
  panel.update(output=str(base/(name+'-batched-v1')),guard=str(guard),script=str(project/'scripts/hartford-attention/evaluate.py'))
  if Path(panel['output']).exists():raise FileExistsError('Endpoint exists')
 launch['evaluation']=launch['evaluations']['head-to-head']
 launch['source_amendments'].append(dict(kind=record['kind'],record=launch['attention_redo']['record'],sha256=launch['attention_redo']['sha256']))
 launch['source_hashes']={str(f.relative_to(project)):sha(f) for f in project.rglob('*') if f.is_file() and '.local' not in f.relative_to(project).parts}
 launch['source_overlay_sha256'].update({k:v for k,v in launch['source_hashes'].items() if old['source_hashes'].get(k)!=v})
 launch['preserved_files'].update(preserved)
 launch['preserved_files'].update({str(Path(old['project'])/k):v for k,v in old['source_hashes'].items()})
 # Seal completed benchmark evidence, all previous guards and amendment files.
 for directory in (archive,):
  for f in directory.rglob('*'):
   if f.is_file():launch['preserved_files'][str(f)]=sha(f)
 for f in (output/'attention-transfer.json',output/'fork-provenance.json'):
  launch['preserved_files'][str(f)]=sha(f)
 for f in (output/'checkpoints/round-0000').iterdir():launch['preserved_files'][str(f)]=sha(f)
 for f in (output/'attention-opponents').iterdir():launch['preserved_files'][str(f)]=sha(f)
 command=[old['remote']['venv_python'],'-u',launch['orchestration_script'],'--launch',old['remote_launch']]
 write(control/'command.json',command)
 supervised=list(old['supervisor_argv'])
 for flag,value in (('--root',guard),('--command',control/'command.json'),('--cwd',project)):
  supervised[supervised.index(flag)+1]=str(value)
 # Supervisor logic is unchanged and its original frozen script stays pinned.
 shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
 shell+=['export '+k+'='+shlex.quote(v) for k,v in env.items()]
 shell+=['cd '+shlex.quote(str(project)),'exec '+shlex.join(supervised)]
 (control/'launch.sh').write_text('\n'.join(shell)+'\n');subprocess.run(['/bin/bash','-n',str(control/'launch.sh')],check=True)
 launch.update(command_argv=command,supervisor_argv=supervised)
 for f in (control/'command.json',control/'launch.sh'):launch['preserved_files'][str(f)]=sha(f)
 for name in launch['source_hashes']:(project/name).chmod(0o444)
 # Validate static provenance before publishing; the runner verifies full CP0 admission under its own locks.
 test_launch=control/'admission-launch.json';write(test_launch,launch)
 admission=r"""
import sys,json
from pathlib import Path
from patchwork_automaton.neural.devices import configure_runtime
configure_runtime('cpu',hide_gpu=True)
sys.path.insert(0,sys.argv[1])
from audit_training import verify_static,validate_matched_configs,verify_attention_redo
launch=json.load(sys.stdin);count=verify_static(launch);validate_matched_configs(launch)
print(json.dumps(dict(passed=True,preserved_files_checked=count,attention_redo=verify_attention_redo(launch))))
"""
 check=subprocess.run([old['remote']['venv_python'],'-c',admission,str(project/'scripts/hartford-attention')],cwd=project,env=dict(os.environ,**dict(env,CUDA_VISIBLE_DEVICES='-1')),input=json.dumps(launch),text=True,capture_output=True,timeout=240)
 (control/'admission-stdout.log').write_text(check.stdout);(control/'admission-stderr.log').write_text(check.stderr)
 if check.returncode:raise RuntimeError('Admission failed: '+check.stderr)
 pins_check(preserved);no_owned()
 launch['status']='running';write(old['remote_launch'],launch)
 # Handoff run/orchestrator locks before child LOCK_NB admission; retain launch lock.
 for handle in handles[1:]:fcntl.flock(handle,fcntl.LOCK_UN)
 subprocess.run(['tmux','new-session','-d','-s',launch['session'],'/bin/bash '+shlex.quote(launch['launcher'])],check=True)
 write(control/'start-receipt.json',dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),initial_checkpoint=0,control_retrained=False,guard=str(guard)))
 print(json.dumps(launch))
'''

def main():
    backup=HERE/'launch-before-batched-redo-v1.json'
    if backup.exists():raise FileExistsError('Redo already published')
    launch=json.loads((HERE/'launch.json').read_text())
    ops={name:base64.b64encode((HERE/name).read_bytes()).decode() for name in ('audit_training.py','evaluate.py','finalize.py','monitor.py','redo_suite.py')}
    value=remote(launch,PUBLISH,dict(ops=ops,regression_log=base64.b64encode((HERE/'batched-redo-regression.log').read_bytes()).decode()),'batched-redo-publish')
    backup.write_text(json.dumps(launch,indent=2)+'\n');(HERE/'launch.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:value[k] for k in ('status','project','guard','control','attention_redo')},indent=2))

if __name__=='__main__':main()
