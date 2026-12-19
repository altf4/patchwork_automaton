"""Start the validated evaluation-only recovery once, under unchanged guards."""
import contextlib, fcntl, json, os, shlex, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

launch=json.load(sys.stdin)['launch'];base=Path(launch['output']);control=Path(launch['control'])
if json.loads(Path(launch['remote_launch']).read_text())!=launch:raise ValueError('Launch changed')
sys.path.insert(0,str(Path(launch['evaluation']['script']).parent))
from evaluate import validate_recovery, sha
from audit_training import verify_static
with (control/'start.lock').open('a') as start_lock:
    fcntl.flock(start_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (control/'start-receipt.json').exists() or Path(launch['guard']).exists():raise FileExistsError('Recovery already attempted')
    with contextlib.ExitStack() as stack:
        for p in [base/'orchestrator.lock',base/'control/run.lock',base/'gae/run.lock',base/'control-vs-parent/run.lock']:
            lock=stack.enter_context(p.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record=validate_recovery(launch);verify_static(launch)
        accepted=json.loads((Path(launch['evaluation_recovery']['record']).parent/'acceptance.json').read_text())
        if (not accepted.get('passed') or accepted.get('games_validated')!=10000 or accepted.get('games_to_replay')!=0
                or accepted.get('amendment_sha256')!=launch['evaluation_recovery']['sha256']):raise ValueError('Recovery acceptance missing')
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                if int(p.parent.name)==os.getpid():continue
                args=p.read_bytes().split(b'\0')
                if any(a==b'examples.train_hartford_ppo' or (str(base).encode() in a and (a.endswith(b'/evaluate.py') or a.endswith(b'/run_suite.py') or a.endswith(b'/recovery_run_suite.py'))) for a in args):raise RuntimeError('Owned process active')
            except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        if shutil.disk_usage(base).free<32*1024**3:raise RuntimeError('Disk admission below 32 GiB')
        if int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))<1536*1024:raise RuntimeError('Physical memory admission below 1536 MiB')
        original=json.loads(Path(record['original_launch']['path']).read_text())
        expected=list(original['supervisor_argv']);expected[expected.index('--root')+1]=launch['guard'];expected[expected.index('--command')+1]=str(control/'command.json')
        if launch['supervisor_argv']!=expected:raise ValueError('Resource guard changed')
        command=json.loads((control/'command.json').read_text())
        if command!=launch['command_argv'] or not command[2].endswith('/recovery_run_suite.py'):raise ValueError('Wrong recovery orchestration')
        subprocess.run(['/bin/bash','-n',launch['launcher']],check=True)
    subprocess.run(['tmux','new-session','-d','-s',launch['session'],'/bin/bash '+shlex.quote(launch['launcher'])],check=True)
    receipt={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'guard':launch['guard'],
       'control':launch['control'],'amendment_sha256':launch['evaluation_recovery']['sha256'],
       'training_restarted':False,'retained_evaluation_games':10000,'remaining_evaluation_games':20000}
    (control/'start-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))
