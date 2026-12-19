"""Stage the explicitly authorized full attention redo without altering its old arm."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE_COMMON=r'''
import base64,copy,fcntl,hashlib,json,os,shlex,shutil,subprocess,sys
from contextlib import ExitStack
from pathlib import Path
from datetime import datetime,timezone
p=json.load(sys.stdin);old=p['launch'];base=Path(old['output']);archive=base/'batched-attention-redo-v1';project=base/'project-batched-v3'
def read(path):return json.loads(Path(path).read_text())
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('w') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 tmp.replace(path)
def pins_check(pins):
 for path,digest in pins.items():
  if sha(path)!=digest:raise ValueError('Preserved artifact changed: '+path)
def no_owned():
 guard=read(Path(old['guard'])/'guard-status.json')
 if guard.get('guard_exit_code')!=143 or guard.get('status')!='stopped':raise ValueError('Previous guard not intentionally stopped')
 for proc in Path('/proc').glob('[0-9]*'):
  try:
   if int(proc.name)==os.getpid():continue
   args=(proc/'cmdline').read_bytes().split(b'\0')
   if os.getpgid(int(proc.name))==guard['process_group'] or b'examples.train_hartford_ppo' in args:raise ValueError('Owned learner remains')
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
no_owned()
if read(old['remote_launch'])!=old:raise ValueError('Authoritative launch changed')
preserved=read(archive/'preservation.json')['preserved_files'];pins_check(preserved)
pins_check(old['preserved_files']);pins_check(old['engine_files']);pins_check({str(Path(old['project'])/k):v for k,v in old['source_hashes'].items()})
if shutil.disk_usage(base).free<32*1024**3:raise RuntimeError('32GiB disk admission failed')
if int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))<1536*1024:raise RuntimeError('Physical memory admission failed')
'''
STAGE=r'''
with ExitStack() as locks:
 for path in [base/'launch-admission.lock',base/'orchestrator.lock',*[Path(a['output'])/'run.lock' for a in old['arms'].values()]]:
  f=locks.enter_context(path.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 no_owned()
 if read(old['remote_launch'])!=old:raise ValueError('Authoritative launch changed under lock')
 if project.exists():raise FileExistsError('Candidate already staged; inspect rather than replace it')
 shutil.copytree(old['project'],project,symlinks=True,ignore=shutil.ignore_patterns('.local','__pycache__'))
 (project/'.local').mkdir()
 for src in (Path(old['project'])/'.local').iterdir():
  if not src.is_symlink():raise ValueError('Expected shared native-library symlink')
  (project/'.local'/src.name).symlink_to(os.readlink(src),target_is_directory=src.is_dir())
 allowed={'src/patchwork_automaton/neural/compact_attention_model.py','tests/test_compact_attention.py','tests/test_compact_attention_batched.py','scripts/hartford-attention/attention_benchmark.py'}
 if not set(p['files'])<=allowed:raise ValueError('Unexpected candidate overlay')
 for name,data in p['files'].items():
  dest=project/name
  if dest.exists():dest.unlink()
  dest.write_bytes(base64.b64decode(data,validate=True))
  dest.chmod(0o444)
 files={str(f.relative_to(project)):sha(f) for f in project.rglob('*') if f.is_file() and '.local' not in f.relative_to(project).parts}
 changed={k for k in files.keys()|old['source_hashes'].keys() if files.get(k)!=old['source_hashes'].get(k)}
 if not changed<=allowed:raise ValueError('Unexpected copied-source changes: '+str(changed))
 record=dict(status='candidate_staged',project=str(project),files=files,changed=sorted(changed),model_sha256=files['src/patchwork_automaton/neural/compact_attention_model.py'],created_at=datetime.now(timezone.utc).isoformat())
 write(archive/'candidate-source.json',record)
 print(json.dumps({k:record[k] for k in ('status','project','changed','model_sha256')}))
'''

def remote(launch,code,payload,label):
    command=shlex.join(['python3','-c',REMOTE_COMMON+code])
    r=subprocess.run(launch['remote']['ssh_argv_prefix']+[command],input=json.dumps(dict(launch=launch,**payload)),text=True,capture_output=True,timeout=600)
    (HERE/(label+'-stdout.log')).write_text(r.stdout);(HERE/(label+'-stderr.log')).write_text(r.stderr)
    if r.returncode:raise RuntimeError(r.stderr+'\n'+r.stdout)
    return json.loads(r.stdout)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('stage',));args=parser.parse_args()
    launch=json.loads((HERE/'launch.json').read_text())
    files={'src/patchwork_automaton/neural/compact_attention_model.py':ROOT/'src/patchwork_automaton/neural/compact_attention_model.py','tests/test_compact_attention.py':ROOT/'tests/test_compact_attention.py','scripts/hartford-attention/attention_benchmark.py':HERE/'attention_benchmark.py'}
    extra=ROOT/'tests/test_compact_attention_batched.py'
    if extra.exists():files['tests/test_compact_attention_batched.py']=extra
    value=remote(launch,STAGE,dict(files={k:base64.b64encode(v.read_bytes()).decode() for k,v in files.items()}),'batched-redo-stage')
    (HERE/'batched-redo-stage.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))

if __name__=='__main__':main()
