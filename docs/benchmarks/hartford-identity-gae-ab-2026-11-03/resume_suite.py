"""Resume an explicitly paused GAE arm without rerunning the completed control."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

from audit_training import read,verify_static


def write(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',type=Path,required=True)
    args=parser.parse_args();launch=read(args.launch);base=Path(launch['output'])
    resume=read(launch['resume_record']);verify_static(launch)
    if not resume.get('user_authorized_resume') or resume.get('paused_gae_round')!=5:
        raise ValueError('Missing explicit checkpoint-5 pause/resume authorization')
    control=read(Path(launch['arms']['control']['output'])/'report.json')
    if control['status']!='complete' or control['completed_games']!=50000:
        raise ValueError('Completed control must remain complete; never retrain it')
    gae=read(Path(launch['arms']['gae']['output'])/'report.json')
    if gae['completed_games']<5000:
        raise ValueError('GAE lost committed progress')
    for number,pins in resume['paused_gae_checkpoints'].items():
        if gae['checkpoints'].get(number)!=pins:raise ValueError('Paused checkpoint pins changed')
    ops=Path(__file__).resolve().parent

    def audit(name=None):
        command=[sys.executable,str(ops/'audit_training.py'),'--launch',str(args.launch)]
        if name:command+=['--arm',name]
        result=subprocess.run(command,cwd=launch['project'],capture_output=True,text=True,check=True)
        value=json.loads(result.stdout)
        if value.get('passed') is not True:raise ValueError('Training audit failed')
        return value

    # Recheck control read-only; its original audit remains preserved.
    write(Path(launch['control'])/'control-audit-recheck.json',audit('control'))
    if gae['status']!='complete':
        if gae['status']!='running' or gae['completed_games']!=5000:
            raise ValueError('Unexpected paused arm status; inspect before resuming')
        write(base/'progress.json',dict(phase='gae',status='running',
            resumed_at=datetime.now(timezone.utc).isoformat(),resumed_from_checkpoint=5))
        command=launch['arms']['gae']['command']
        if '--resume' not in command:raise ValueError('Ordinary --resume is required')
        subprocess.run(command,cwd=launch['project'],check=True)
    verify_static(launch)
    write(base/'gae-audit.json',audit('gae'))
    write(Path(launch['training_audit']),audit())
    write(base/'progress.json',dict(phase='head_to_head',status='running',
        at=datetime.now(timezone.utc).isoformat()))
    subprocess.run([sys.executable,launch['evaluation']['script'],'--launch',str(args.launch)],check=True)
    verify_static(launch)
    write(base/'progress.json',dict(phase='complete',status='complete',collection_games=100000,
        training_games=80000,holdout_games=20000,evaluation_games=10000,
        at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
