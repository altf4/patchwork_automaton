"""Freeze verified evaluation operations and record immutable recovery evidence."""
import contextlib, fcntl, hashlib, json, os, shlex, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

s=json.load(sys.stdin);old=s['launch'];base=Path(old['output'])
archive=base/'handoff-verification-recovery-v1'
ops=base/'project-handoff-v2/scripts/hartford-gae99'
control=base/'run-handoff-recovery-v1-launch';guard=base/'run-handoff-recovery-v1-guard'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix(p.suffix+'.tmp');temporary.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');temporary.replace(p)
def no_owned():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if int(p.parent.name)==os.getpid():continue
            args=p.read_bytes().split(b'\0')
            if any(a==b'examples.train_hartford_ppo' or (str(base).encode() in a and (a.endswith(b'/evaluate.py') or a.endswith(b'/run_suite.py') or a.endswith(b'/recovery_run_suite.py'))) for a in args):raise RuntimeError('Owned process active: '+p.parent.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
with contextlib.ExitStack() as stack:
    for p in [base/'orchestrator.lock',base/'control/run.lock',base/'gae/run.lock',base/'control-vs-parent/run.lock']:
        lock=stack.enter_context(p.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    no_owned()
    if ops.exists() or control.exists() or guard.exists():raise FileExistsError('Recovery already staged or launched')
    if json.loads(Path(old['remote_launch']).read_text())!=old:raise ValueError('Authoritative launch changed')
    preservation_path=archive/'preservation.json'
    if sha(preservation_path)!=s['preservation_sha256']:raise ValueError('Preservation evidence changed')
    preservation=json.loads(preservation_path.read_text())
    pinned=dict(preservation['immutable_inputs']);pinned[str(preservation_path)]=sha(preservation_path)
    for path,v in preservation['original_files'].items():
        if sha(path)!=v['sha256'] or sha(v['archive'])!=v['sha256']:raise ValueError('Original or archive changed: '+path)
        pinned[v['archive']]=v['sha256']
        # Only launch and active panel progress are expected to change during resume.
        if path not in (old['remote_launch'],str(base/'control-vs-parent/progress.json')):pinned[path]=v['sha256']
    for p in [base/'progress.json',base/'control-audit.json',base/'gae-audit.json']:
        dest=archive/'original'/p.name
        if dest.exists():raise FileExistsError(dest)
        shutil.copy2(p,dest);pinned[str(dest)]=sha(dest)
        if p.name!='progress.json':pinned[str(p)]=sha(p)
    ops.mkdir(parents=True)
    ops_files={}
    for name,text in s['ops'].items():
        p=ops/name
        if p.resolve().parent!=ops.resolve():raise ValueError('Invalid operation filename')
        p.write_text(text);ops_files[str(p)]=sha(p)
        p.chmod(0o444)
    for name,text in s['evidence'].items():
        p=archive/name
        if p.exists():raise FileExistsError(p)
        p.write_text(text);pinned[str(p)]=sha(p)
    failures=sorted((base/'control-vs-parent/failures').glob('*.json'))
    if len(failures)!=1:raise ValueError('Expected exactly one postcollection attempt failure')
    failure=json.loads(failures[0].read_text())
    if failure.get('error')!="ValueError('Published outcomes differ from original completed handoffs')":raise ValueError('Different failure requires investigation')
    historical={'manifest':str(base/'control-vs-parent/manifest.json'),'manifest_sha256':sha(base/'control-vs-parent/manifest.json'),
        'schedule':str(base/'control-vs-parent/schedule.json'),'schedule_sha256':sha(base/'control-vs-parent/schedule.json'),
        'resolved_failures':{str(p):sha(p) for p in failures}}
    record={'schema':1,'amendment':'completed-handoff-telemetry-verification-v1','training_project':old['project'],
        'original_launch':{'path':str(archive/'original/launch.json'),'sha256':sha(archive/'original/launch.json')},
        'preserved_files':pinned,'ops_files':ops_files,'historical_evaluations':{'control-vs-parent':historical},
        'reason':'All 10000 gameplay records match original handoffs; permit only the six validated collector-added telemetry fields.',
        'gameplay_source_unchanged':True,'games_replayed':0,'training_restarted':False,
        'created_at':datetime.now(timezone.utc).isoformat()}
    record_path=archive/'amendment.json';write(record_path,record)
    launch=json.loads(json.dumps(old));launch.update(status='recovery_prepared',guard=str(guard),control=str(control),
        operational_source=str(ops.parent.parent),evaluation_recovery={'record':str(record_path),'sha256':sha(record_path)})
    for spec in launch['evaluations'].values():spec.update(script=str(ops/'evaluate.py'),guard=str(guard))
    launch['evaluation']=dict(launch['evaluations']['head-to-head'])
    launch['command_argv']=[old['remote']['venv_python'],'-u',str(ops/'recovery_run_suite.py'),'--launch',old['remote_launch']]
    launch['orchestration_script']=str(ops/'recovery_run_suite.py')
    argv=list(old['supervisor_argv']);argv[argv.index('--root')+1]=str(guard);argv[argv.index('--command')+1]=str(control/'command.json')
    launch.update(supervisor_argv=argv,launcher=str(control/'launch.sh'),session=old['session']+'-handoff-recovery-v1')
    control.mkdir();write(control/'command.json',launch['command_argv'])
    shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
    shell+=['export '+k+'='+shlex.quote(v) for k,v in old['environment'].items()]
    shell+=['cd '+shlex.quote(old['project']),'exec '+shlex.join(argv)]
    Path(launch['launcher']).write_text('\n'.join(shell)+'\n')
    subprocess.run(['/bin/bash','-n',launch['launcher']],check=True)
    sys.path.insert(0,str(ops))
    import evaluate
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    evaluate.validate_recovery(launch)
    manifest=evaluate.input_manifest(launch,'control-vs-parent')
    planned=evaluate.schedule(manifest['config'],HARTFORD_DECKS,manifest['models']['parent']['sha256'])
    manifest['schedule_sha256']=evaluate.value_sha(planned)
    if manifest!=json.loads((base/'control-vs-parent/manifest.json').read_text()):raise ValueError('Original manifest was not preserved')
    rows=evaluate.load_results(base/'control-vs-parent',planned,allowed_failures=evaluate.resolved_failures(launch,'control-vs-parent'))
    evaluate.verify_handoffs(base/'control-vs-parent',planned,rows)
    if len(rows)!=10000:raise ValueError('Original completed panel not fully reusable')
    validation={'passed':True,'games_validated':len(rows),'games_to_replay':0,'training_games_to_run':0,
       'new_evaluation_games_remaining':20000,'original_manifest_sha256':sha(base/'control-vs-parent/manifest.json'),
       'new_source':str(ops),'amendment_sha256':sha(record_path),'owned_processes':[]}
    write(archive/'acceptance.json',validation)
    no_owned();write(Path(old['remote_launch']),launch)
    print(json.dumps({'summary':validation,'launch':launch,'record':record}))
