"""Resume the explicit user pause with unchanged training and preserved games."""
import base64
import json
from pathlib import Path
import shlex
import subprocess

BASE = Path(__file__).resolve().parent
REMOTE = r'''
from contextlib import ExitStack
from datetime import datetime, timezone
import base64, fcntl, json, os, shlex, shutil, subprocess, sys
from pathlib import Path
import numpy as np

payload=json.load(sys.stdin);old=payload['launch'];base=Path(old['output'])
sys.path.insert(0,str(Path(old['evaluation']['script']).parent))
from audit_training import verify_static,finite_checkpoint,validate_matched_configs,sha,read
from examples.train_hartford_ppo import checkpoint_hashes,planned_training,read_collection

def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def no_learner():
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=path.read_bytes().split(b'\0')
            if b'examples.train_hartford_ppo' in args:
                raise RuntimeError('A learner remains active; do not launch another')
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            pass

with ExitStack() as locks:
    handles=[]
    for path in [base/'launch-admission.lock',base/'orchestrator.lock',
                 *[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
        handle=locks.enter_context(path.open('a'))
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handles.append(handle)
    if read(old['remote_launch'])!=old or old.get('status')!='paused':
        raise ValueError('Remote launch changed or experiment is not paused')
    no_learner();checked=verify_static(old);validate_matched_configs(old)
    if shutil.disk_usage(base).free<32*1024**3:
        raise RuntimeError('Need32GiB free disk')
    available=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines()
                       if v.startswith('MemAvailable:')))*1024
    if available<1536*1024**2:
        raise RuntimeError('Insufficient physical memory')
    pause_path=Path(old['user_pause']['record'])
    if sha(pause_path)!=old['user_pause']['sha256']:
        raise ValueError('Pause record changed')
    pause=read(pause_path);archive=pause_path.parent
    guard=read(Path(old['guard'])/'guard-status.json')
    if (guard!=pause['guard'] or guard.get('status')!='stopped'
            or guard.get('reason')!='signal' or guard.get('signal')!=15
            or guard.get('guard_exit_code')!=143
            or not guard['windows_awake']['release'].get('graceful_release')):
        raise ValueError('Missing intentional stopped pause guard')
    if (pause.get('status')!='paused' or not pause.get('user_authorized_pause')
            or pause.get('interrupted_phase')!='round5_gpu_update'
            or not pause.get('uncommitted_update_must_be_recomputed')):
        raise ValueError('Unexpected pause state')
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if os.getpgid(int(proc.name))==guard['process_group']:
                raise RuntimeError('Old owned process group remains')
        except (ProcessLookupError,FileNotFoundError):
            pass
    for path,digest in pause['archive_hashes'].items():
        if sha(path)!=digest:raise ValueError('Pause evidence changed: '+path)
    reports={}
    for name,arm in old['arms'].items():
        root=Path(arm['output']);report=read(root/'report.json');reports[name]=report
        count=50 if name=='control' else 4
        if (sha(root/'report.json')!=sha(archive/name/'report.json')
                or report['completed_games']!=count*1000
                or report['status']!=('complete' if name=='control' else 'running')
                or report['checkpoints']!=pause['arms'][name]['checkpoint_hashes']
                or set(report['checkpoints'])!={str(i) for i in range(count+1)}
                or read(root/'checkpoints/latest.json')!={'checkpoint':f'round-{count:04d}'}):
            raise ValueError('Arm changed since user pause: '+name)
        actual=sorted(p.name for p in (root/'checkpoints').glob('round-*') if p.is_dir())
        if actual!=[f'round-{i:04d}' for i in range(count+1)]:
            raise ValueError('Unexpected checkpoint directories')
        for number,pins in report['checkpoints'].items():
            cp=root/'checkpoints'/f'round-{int(number):04d}'
            if checkpoint_hashes(cp)!=pins:raise ValueError('Changed checkpoint: '+str(cp))
            finite_checkpoint(cp,arm['config']['architecture'])
            state=read(cp/'state.json')
            if state['round']!=int(number) or state['config']!=arm['config']:
                raise ValueError('Changed checkpoint configuration')
            rng=state['trainer_rng_state'];bitgen=getattr(np.random,rng['bit_generator'])()
            bitgen.state=rng
            if bitgen.state!=rng:raise ValueError('Invalid saved trainer RNG')
        for row in report['rounds']:
            if sha(row['games_file'])!=row['games_sha256']:
                raise ValueError('Committed games changed')
        if list((root/'rollouts').glob('round-*/failures/*.json')):
            raise ValueError('Unresolved game failure')
        retained=read(archive/name/'retained-rollout-hashes.json')
        for path,digest in retained.items():
            if sha(path)!=digest:raise ValueError('Retained rollout changed: '+path)
    arm=old['arms']['attention'];root=Path(arm['output']);partial=root/'rollouts/round-0005'
    archived=archive/'attention/uncommitted-round'
    live_files={str(p.relative_to(partial)):sha(p) for p in partial.rglob('*') if p.is_file()}
    archived_files={str(p.relative_to(archived)):sha(p) for p in archived.rglob('*') if p.is_file()}
    if live_files!=archived_files:raise ValueError('Uncommitted round differs from preserved original')
    planned=planned_training(arm['config'],5)
    for game in planned:
        if game['opponent_kind']=='frozen_neural':
            version=str(game['opponent_version']);external=arm['config']['fork']['external_opponents'].get(version)
            game['opponent_checkpoint_sha256']=(external['hashes']['policy.keras'] if external
                                              else reports['attention']['checkpoints'][version]['policy.keras'])
    if read(partial/'schedule.json')!=planned:raise ValueError('Round5 schedule changed')
    rows=read_collection(partial,planned,4)
    if len(rows)!=1000:raise ValueError('Expected all1000 saved round5 games')
    for panel in old['evaluations'].values():
        endpoint=Path(panel['output'])
        if endpoint.exists() and any(endpoint.iterdir()):
            raise ValueError('Endpoint already started; inspect before resuming')
    control=base/'run-resume-v1-launch';newguard=base/'run-resume-v1-guard'
    if control.exists() or newguard.exists():
        raise FileExistsError('Resume already staged; inspect instead of duplicating it')
    control.mkdir();ops=control/'ops';ops.mkdir()
    shutil.copy2(old['remote_launch'],control/'launch-before.json')
    for name in ('audit_training.py','evaluate.py'):
        shutil.copy2(Path(old['evaluation']['script']).with_name(name),ops/name)
    (ops/'run_suite.py').write_bytes(base64.b64decode(payload['orchestrator'],validate=True))
    for file in ops.iterdir():
        subprocess.run([old['remote']['venv_python'],'-c',
                        'import ast,sys;ast.parse(open(sys.argv[1]).read())',str(file)],check=True)
    record=dict(schema=1,user_authorized_resume=True,requested_at=datetime.now(timezone.utc).isoformat(),
        reason='User explicitly requested resume and hourly health checks',paused_attention_round=4,
        paused_attention_checkpoints=reports['attention']['checkpoints'],control_games_preserved=50000,
        attention_games_preserved=4000,uncommitted_round=5,uncommitted_collected_games=1000,
        retained_round5_files=len(live_files),old_guard=old['guard'],old_guard_exit_code=143,
        paused_at=pause['paused_at'],training_source_unchanged=True,ordinary_resume=True,
        initial_optimizers_and_rng_preserved=True,protocol_unchanged=True,completed_games_replayed=0,
        preflight_preserved_files_checked=checked,preflight_physical_available_bytes=available,
        pause_record=str(pause_path),pause_record_sha256=sha(pause_path),
        orchestrator_sha256=sha(ops/'run_suite.py'),uncommitted_update_recomputed=True)
    write(control/'resume-record.json',record)
    launch=json.loads(json.dumps(old))
    launch.update(status='resuming',guard=str(newguard),control=str(control),
        launcher=str(control/'launch.sh'),session='hartford-identity-attention-ab-resume-v1',
        resume_record=str(control/'resume-record.json'),orchestration_script=str(ops/'run_suite.py'),
        pause_resume_history=dict(record=str(control/'resume-record.json'),
            previous_launch=str(control/'launch-before.json'),previous_guard=old['guard'],
            pause_record=str(pause_path),paused_at=pause['paused_at'],resumed_at=record['requested_at']))
    launch['user_pause']['resume_requires_user_authorization']=False
    launch['user_pause']['resumed_at']=record['requested_at']
    launch['evaluation'].update(script=str(ops/'evaluate.py'),guard=str(newguard))
    for panel in launch['evaluations'].values():
        panel.update(script=str(ops/'evaluate.py'),guard=str(newguard))
    for path in [*ops.iterdir(),control/'launch-before.json',control/'resume-record.json']:
        launch['preserved_files'][str(path)]=sha(path);path.chmod(0o444)
    for directory in (archive,Path(old['guard'])):
        for path in directory.rglob('*'):
            if path.is_file():launch['preserved_files'][str(path)]=sha(path)
    for name,report in reports.items():
        root=Path(old['arms'][name]['output'])
        for number,pins in report['checkpoints'].items():
            for filename,digest in pins.items():
                launch['preserved_files'][str(root/'checkpoints'/f'round-{int(number):04d}'/filename)]=digest
        if name=='control':
            for filename in ('report.json','manifest.json','progress.json','checkpoints/latest.json'):
                path=root/filename;launch['preserved_files'][str(path)]=sha(path)
            for row in report['rounds']:launch['preserved_files'][row['games_file']]=row['games_sha256']
            path=base/'control-audit.json';launch['preserved_files'][str(path)]=sha(path)
    command=[old['remote']['venv_python'],'-u',str(ops/'run_suite.py'),'--launch',old['remote_launch']]
    write(control/'command.json',command)
    supervised=list(old['supervisor_argv'])
    supervised[supervised.index('--root')+1]=str(newguard)
    supervised[supervised.index('--command')+1]=str(control/'command.json')
    shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
    shell+=['export '+key+'='+shlex.quote(value) for key,value in old['environment'].items()]
    shell+=['cd '+shlex.quote(old['project']),'exec '+shlex.join(supervised)]
    (control/'launch.sh').write_text('\n'.join(shell)+'\n')
    subprocess.run(['/bin/bash','-n',str(control/'launch.sh')],check=True)
    launch.update(command_argv=command,supervisor_argv=supervised)
    for path in (control/'command.json',control/'launch.sh'):
        launch['preserved_files'][str(path)]=sha(path)
    verify_static(launch);no_learner()
    write(old['remote_launch'],launch)
    write(base/'pause-request.json',dict(status='resume_authorized',resumed_at=record['requested_at'],
        previous_pause=str(pause_path),resume_record=str(control/'resume-record.json')))
    # Hand the run locks to the supervisor's child while retaining admission
    # exclusivity. Its orchestrator uses LOCK_NB and must not race these locks.
    for handle in handles[1:]:
        fcntl.flock(handle,fcntl.LOCK_UN)
    subprocess.run(['tmux','new-session','-d','-s',launch['session'],
                    '/bin/bash '+shlex.quote(launch['launcher'])],check=True)
    write(control/'start-receipt.json',dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
        resumed_from_checkpoint=4,saved_round5_games=1000,control_retrained=False,guard=str(newguard)))
    print(json.dumps(launch))
'''


def main():
    original = BASE / 'launch-before-resume-v1.json'
    if original.exists() or (BASE / 'resume-stdout.log').exists():
        raise FileExistsError('Resume already attempted; inspect before taking another action')
    launch = json.loads((BASE / 'launch.json').read_text())
    command = shlex.join(['env', *[f'{k}={v}' for k, v in launch['environment'].items()],
                         launch['remote']['venv_python'], '-c', REMOTE])
    payload = dict(launch=launch,
                   orchestrator=base64.b64encode((BASE / 'resume_suite.py').read_bytes()).decode())
    result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [command],
                            input=json.dumps(payload),text=True,capture_output=True,timeout=240)
    (BASE / 'resume-stdout.log').write_text(result.stdout)
    (BASE / 'resume-stderr.log').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr)
    updated = json.loads(result.stdout)
    original.write_text(json.dumps(launch,indent=2)+'\n')
    (BASE / 'launch.json').write_text(json.dumps(updated,indent=2)+'\n')
    print(json.dumps({k: updated[k] for k in ('status','project','guard','control','resume_record')},indent=2))


if __name__ == '__main__':
    main()
