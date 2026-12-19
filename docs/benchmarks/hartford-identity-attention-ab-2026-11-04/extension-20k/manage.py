"""Prepare, start, and observe the additional head-to-head over approved SSH."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from extension import GAMES, INDEX, KIND, NOTE, SEED


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

PREPARE = r'''
import fcntl,hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys
from contextlib import ExitStack
from pathlib import Path

request=json.load(sys.stdin)
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def publish(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

original_path=Path(request['original_launch'])
if sha(original_path)!=request['original_launch_sha256']:raise ValueError('Original launch changed')
old=read(original_path);base=Path(old['output']);root=base/'head-to-head-extension-20k-v1'
old_script=Path(old['evaluations']['head-to-head']['script'])
sys.path.insert(0,str(old_script.parent))
with ExitStack() as stack:
    for path,mode in [(base/'launch-admission.lock',fcntl.LOCK_EX),
                      (base/'orchestrator.lock',fcntl.LOCK_SH),
                      *((Path(a['output'])/'run.lock',fcntl.LOCK_SH) for a in old['arms'].values())]:
        lock=stack.enter_context(path.open('r'));fcntl.flock(lock,mode|fcntl.LOCK_NB)
    if root.exists():raise FileExistsError('Inspect the existing extension before starting again')
    if shutil.disk_usage(base).free<32*2**30:raise RuntimeError('32 GiB disk admission failed')
    original=load(old_script,'original_attention_evaluator')
    audited=original.audit(old,'head-to-head')
    if (not audited['audit']['passed'] or audited['audit']['games']!=10000
            or audited['audit']['games_gzip_sha256']!=request['original_games_gzip_sha256']
            or original.value_sha(audited['manifest'])!=request['original_manifest_value_sha256']):
        raise ValueError('Original completed head-to-head differs from the local audited results')
    root.mkdir()
    ops=root/'ops';ops.mkdir();control=root/'launch-v1';control.mkdir();guard=root/'guard-v1'
    (root/'run.lock').touch(exist_ok=False)
    if set(request['ops'])!={'evaluate.py','extension.py'}:raise ValueError('Unexpected extension operations')
    for name,body in request['ops'].items():
        path=ops/name;path.write_text(body);path.chmod(0o444)
    support=load(ops/'extension.py','extension')
    sys.modules['extension']=support
    pin_paths=[original_path,Path(old['training_audit'])]
    for directory in [Path(old['guard']),*(Path(p['output']) for p in old['evaluations'].values())]:
        pin_paths.extend(p for p in directory.rglob('*') if p.is_file())
    preserved=root/'original-files.json';publish(preserved,{str(p):sha(p) for p in pin_paths})
    orig_audit=root/'original-audit.json';publish(orig_audit,audited['audit'])
    runner=ops/'extension.py'
    launch_path=root/'launch.json'
    command=[old['remote']['venv_python'],'-u',str(runner),'run','--launch',str(launch_path)]
    command_path=control/'command.json';publish(command_path,command)
    supervisor=list(old['supervisor_argv'])
    for flag,path in (('--root',guard),('--command',command_path)):
        supervisor[supervisor.index(flag)+1]=str(path)
    env=dict(old['environment'],PYTHONPATH=old['environment']['PYTHONPATH']+':'+str(old_script.parent))
    launcher=control/'launch.sh'
    shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
    shell+=['export '+k+'='+shlex.quote(v) for k,v in env.items()]
    shell+=['cd '+shlex.quote(old['project']),'exec '+shlex.join(supervisor)]
    launcher.write_text('\n'.join(shell)+'\n')
    subprocess.run(['/bin/bash','-n',str(launcher)],check=True)
    panel=dict(old['evaluation'],games=support.GAMES,seed=support.SEED,game_index_base=support.INDEX,
               output=str(root/'games-20k'),guard=str(guard),script=str(ops/'evaluate.py'))
    launch=dict(schema=1,status='prepared',output=str(root),project=old['project'],remote=old['remote'],
        remote_launch=str(launch_path),environment=env,guard=str(guard),control=str(control),
        evaluation=panel,evaluations={'head-to-head':panel},session='hartford-attention-extra-20k',
        launcher=str(launcher),supervisor_argv=supervisor,command_argv=command,
        pins={str(p):sha(p) for p in (preserved,orig_audit,launcher,command_path,runner,ops/'evaluate.py')},
        extension=dict(kind=support.KIND,original_launch=str(original_path),
            original_launch_sha256=request['original_launch_sha256'],preservation=str(preserved),
            original_games_gzip_sha256=request['original_games_gzip_sha256'],statistical_note=support.NOTE))
    manifest=support.input_manifest(launch)
    if manifest['models']!=audited['manifest']['models'] or manifest['engine']!=audited['manifest']['engine']:
        raise ValueError('New panel does not use the same frozen checkpoints and engine')
    planned=support.schedule(launch,manifest,original)
    proof=root/'schedule-audit.json'
    publish(proof,dict(passed=True,games=len(planned),original_games=10000,combined_games=30000,
        new_ids=[support.INDEX,support.INDEX+support.GAMES-1],
        new_seeds=[support.SEED,support.SEED+support.GAMES-1],seat_start_strata=400,
        games_per_stratum=50,sha256=original.value_sha(planned)))
    launch['pins'][str(proof)]=sha(proof)
    publish(launch_path,launch)
    print(json.dumps(launch))
'''

START = r'''
import fcntl,hashlib,json,shlex,shutil,subprocess,sys
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
path=Path(sys.argv[1]); raw=path.read_bytes()
if hashlib.sha256(raw).hexdigest()!=sys.argv[2]:raise ValueError('Staged extension launch changed')
launch=json.loads(raw);root=Path(launch['output']);old=json.loads(Path(launch['extension']['original_launch']).read_bytes())
base=Path(old['output'])
with (base/'launch-admission.lock').open('r') as admission:
    fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with ExitStack() as stack:
        for name in (root/'run.lock',base/'orchestrator.lock',*(Path(a['output'])/'run.lock' for a in old['arms'].values())):
            lock=stack.enter_context(name.open('r'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if Path(launch['guard']).exists() or (root/'start-intent.json').exists() or Path(launch['evaluation']['output']).exists():
            raise FileExistsError('The extension has already been attempted')
        if subprocess.run(['tmux','has-session','-t',launch['session']],capture_output=True).returncode==0:
            raise RuntimeError('Extension session already exists')
        mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:')))*1024
        if mem<1536*2**20 or shutil.disk_usage(root).free<32*2**30:raise RuntimeError('Resource admission failed')
        for file,digest in launch['pins'].items():
            with Path(file).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Launch pin changed: '+file)
        with (root/'start-intent.json').open('x') as f:
            json.dump(dict(launch_sha256=sys.argv[2],additional_games=20000),f)
    subprocess.run(['tmux','new-session','-d','-s',launch['session'],
                    '/bin/bash '+shlex.quote(launch['launcher'])],check=True)
    receipt=dict(status='started',started_at=datetime.now(timezone.utc).isoformat(),
                 guard=launch['guard'],launch_sha256=sys.argv[2],additional_games=20000)
    with (root/'start-receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
'''


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def ssh(launch, argv, data=None, timeout=300):
    command = ['env', *[k+'='+v for k, v in launch['environment'].items()], *argv]
    result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [shlex.join(command)],
                            input=data, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-9000:].decode(errors='replace'))
    return result.stdout


def extension_command(launch, action):
    return [launch['remote']['venv_python'], str(Path(launch['output']) / 'ops/extension.py'),
            action, '--launch', launch['remote_launch']]


def prepare():
    original = (BENCH / 'launch.json').read_bytes()
    old = json.loads(original)
    completion = read(BENCH / 'completion.json')
    if completion.get('status') != 'complete' or completion['selected_evaluation_games'] != 30000:
        raise ValueError('Original attention experiment is incomplete')
    src = (BENCH / 'inference-ipc-recovery-v1/ops/evaluate.py').read_bytes()
    if hashlib.sha256(src).hexdigest() != old['source_hashes']['scripts/hartford-attention/evaluate.py']:
        raise ValueError('Local evaluator does not match the frozen runtime source')
    marker = b"def input_manifest(launch, comparison='head-to-head'):\n"
    if src.count(marker) != 1:
        raise ValueError('Unexpected frozen evaluator')
    patched = src.replace(marker, marker + b"    if 'extension' in launch:\n"
        b"        from extension import input_manifest as extension_manifest\n"
        b"        return extension_manifest(launch, comparison)\n", 1)
    manifest = read(BENCH / 'head-to-head/manifest.json')
    audit = read(BENCH / 'head-to-head/audit.json')
    for name in ('head-to-head/manifest.json','head-to-head/audit.json'):
        if hashlib.sha256((BENCH / name).read_bytes()).hexdigest() != completion['artifact_sha256'][name]:
            raise ValueError('Original local evidence changed: ' + name)
    canonical = json.dumps(manifest,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    request = dict(original_launch=old['remote_launch'],
        original_launch_sha256=hashlib.sha256(original).hexdigest(),
        original_games_gzip_sha256=audit['games_gzip_sha256'],
        original_manifest_value_sha256=hashlib.sha256(canonical).hexdigest(),
        ops={'evaluate.py': patched.decode(), 'extension.py': (HERE/'extension.py').read_text()})
    value = json.loads(ssh(old,[old['remote']['venv_python'],'-c',PREPARE],
                           json.dumps(request).encode(),timeout=600))
    raw = ssh(value,['cat',value['remote_launch']])
    if json.loads(raw) != value:
        raise ValueError('Fetched extension launch differs')
    with (HERE/'launch.json').open('xb') as f:f.write(raw)
    print(json.dumps(dict(status='prepared',guard=value['guard'],games=GAMES,
                         id_range=[INDEX,INDEX+GAMES-1],seed_range=[SEED,SEED+GAMES-1]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','start','status'))
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
        return
    raw=(HERE/'launch.json').read_bytes()
    launch=json.loads(raw)
    if action=='start':
        value=json.loads(ssh(launch,[launch['remote']['venv_python'],'-c',START,
                                    launch['remote_launch'],hashlib.sha256(raw).hexdigest()]))
        save(HERE/'start-receipt.json',value)
    else:
        value=json.loads(ssh(launch,extension_command(launch,'status'),timeout=300))
        path=HERE/'latest-snapshot.json'
        previous=read(path) if path.exists() else {}
        if previous:
            history=HERE/'monitor-history';history.mkdir(exist_ok=True)
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            (history/(stamp+'.json')).write_bytes(path.read_bytes())
        keys=('durable_games','handoffs','log_bytes')
        value['previous_observed_at']=previous.get('observed_at')
        value['progress_changed']=any(value.get(k)!=previous.get(k) for k in keys)
        value['last_progress_at']=(value['observed_at'] if value['progress_changed']
                                   else previous.get('last_progress_at',value['observed_at']))
        save(path,value)
    print(json.dumps({k:v for k,v in value.items() if k!='guard'},indent=2))


if __name__=='__main__':main()
