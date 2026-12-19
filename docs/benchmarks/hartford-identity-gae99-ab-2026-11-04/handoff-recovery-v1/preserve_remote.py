import contextlib, fcntl, hashlib, json, os, shutil, sys
from pathlib import Path
from datetime import datetime, timezone

launch=json.load(sys.stdin)['launch']; base=Path(launch['output'])
archive=base/'handoff-verification-recovery-v1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def live():
    owned=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().split(b'\0')
            if int(p.parent.name)==os.getpid():continue
            if any(b'examples.train_hartford_ppo'==a or (str(base).encode() in a and (a.endswith(b'/evaluate.py') or a.endswith(b'/run_suite.py'))) for a in args):owned.append(int(p.parent.name))
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    if owned:raise RuntimeError(f'Owned workers remain: {owned}')
    return owned
with contextlib.ExitStack() as stack:
    for p in [base/'orchestrator.lock',base/'control/run.lock',base/'gae/run.lock',base/'control-vs-parent/run.lock']:
        lock=stack.enter_context(p.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    live()
    if archive.exists():raise FileExistsError(archive)
    archive.mkdir()
    originals={}
    for src in [Path(launch['remote_launch']),Path(launch['guard']),Path(launch['control']),base/'control-vs-parent',Path(launch['training_audit']),base/'control-training-audit.json',base/'gae-training-audit.json']:
        if not src.exists():
            if src.name.endswith('-training-audit.json'):continue
            raise FileNotFoundError(src)
        dest=archive/'original'/src.relative_to(base)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():shutil.copytree(src,dest)
        else:shutil.copy2(src,dest)
        for f in ([src] if src.is_file() else sorted(src.rglob('*'))):
            if f.is_file():
                h=sha(f);copy=archive/'original'/f.relative_to(base)
                if sha(copy)!=h:raise ValueError(f'Archive mismatch: {f}')
                originals[str(f)]={'sha256':h,'archive':str(copy)}
    original_manifest=json.loads((base/'control-vs-parent/manifest.json').read_text())
    immutable=dict(original_manifest['files'])
    for path,h in immutable.items():
        if sha(path)!=h:raise ValueError(f'Immutable input changed: {path}')
    preserved={'schema':1,'created_at':datetime.now(timezone.utc).isoformat(),'original_files':originals,'immutable_inputs':immutable,
       'reason':'Post-collection handoff equality incorrectly rejected six collector-added telemetry fields; no gameplay differences',
       'owned_processes':live(),'locks':['orchestrator.lock','control/run.lock','gae/run.lock','control-vs-parent/run.lock']}
    target=archive/'preservation.json';target.write_text(json.dumps(preserved,indent=2,sort_keys=True)+'\n')
    summary={'archive':str(archive),'preservation_sha256':sha(target),'original_files':len(originals),'immutable_inputs':len(immutable),'games':len(list((base/'control-vs-parent/games').glob('*.json'))),'handoffs':len(list((base/'control-vs-parent/handoffs').glob('*.json'))),'owned_processes':[]}
    print(json.dumps({'summary':summary}))
