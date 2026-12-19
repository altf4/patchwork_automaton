"""Resume only audited evaluation work after the handoff telemetry verifier repair.

Training is complete. This orchestration contains no training command, keeps the
original training audit byte-identical and requires the original 10K completed
control-versus-parent outcomes before any subprocess can collect further games.
"""
import argparse
import fcntl
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from audit_training import read, sha, verify_static
from evaluate import (input_manifest, load_results, resolved_failures, schedule,
                      validate_recovery, verify_handoffs)


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def run(launch_path):
    launch=read(launch_path);base=launch_path.parent
    if validate_recovery(launch) is None:
        raise ValueError('This evaluation-only resume requires a recorded validated repair')
    verify_static(launch)
    for name in ('control','gae'):
        report=read(Path(launch['arms'][name]['output'])/'report.json')
        if report.get('status')!='complete' or report.get('completed_games')!=50000:
            raise ValueError('Evaluation-only recovery requires both completed training arms')
    original_audit=Path(launch['training_audit']);original_digest=sha(original_audit)
    original=read(original_audit)
    audit=subprocess.run([sys.executable,str(Path(__file__).with_name('audit_training.py')),
        '--launch',str(launch_path)],capture_output=True,text=True,check=True)
    refreshed=json.loads(audit.stdout)
    if (refreshed.get('passed') is not True or refreshed.get('games')!=100000
            or set(refreshed.get('arms',{}))!={'control','gae'}
            or any(refreshed.get(key)!=original.get(key) for key in ('passed','games','arms'))):
        raise ValueError('Read-only training re-audit differs from preserved completed training')
    if sha(original_audit)!=original_digest:
        raise ValueError('Original training audit changed during read-only re-audit')
    reaudit_path=Path(launch['control'])/'training-reaudit.json'
    if reaudit_path.exists():
        previous=read(reaudit_path)
        if any(previous.get(key)!=refreshed.get(key) for key in ('passed','games','arms')):
            raise ValueError('Existing recovery training audit differs')
    else:write(reaudit_path,refreshed)
    # This panel already finished every game. Its repaired verification must not collect.
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    comparison='control-vs-parent';manifest=input_manifest(launch,comparison)
    config=manifest['config'];planned=schedule(config,HARTFORD_DECKS,manifest['models'][config['opponent']]['sha256'])
    root=Path(launch['evaluations'][comparison]['output'])
    rows=load_results(root,planned,allowed_failures=resolved_failures(launch,comparison))
    if len(rows)!=10000 or set(rows)!={r['index'] for r in planned}:
        raise ValueError('Recovery must retain all 10K completed control-versus-parent games')
    verify_handoffs(root,planned,rows)
    for comparison in ('control-vs-parent','gae-vs-parent','head-to-head'):
        write(base/'progress.json',dict(phase=comparison,status='running',evaluation_only_recovery=True,
            at=datetime.now(timezone.utc).isoformat()))
        panel=launch['evaluations'][comparison]
        subprocess.run([sys.executable,panel['script'],'--launch',str(launch_path),
            '--comparison',comparison],check=True)
        verify_static(launch)
        if sha(original_audit)!=original_digest:
            raise ValueError('Original completed training audit changed during evaluation')
    write(base/'progress.json',dict(phase='complete',status='complete',evaluation_only_recovery=True,
        collection_games=100000,training_games=80000,holdout_games=20000,evaluation_games=30000,
        at=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch',type=Path,required=True)
    args=parser.parse_args()
    with (args.launch.parent/'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.launch)


if __name__=='__main__':main()
