"""Freeze and prepare the matched 2x50K identity-attention experiment; do not launch."""
import base64
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREVIOUS=HERE.parent/'hartford-identity-opponents-ab-2026-11-03/launch.json'
REMOTE_BASE='/home/altf4/benchmarks/hartford-identity-attention-ab-20261104'
OVERLAYS=('examples/train_hartford_ppo.py',
 'src/patchwork_automaton/neural/advantages.py','src/patchwork_automaton/neural/compact_ppo.py',
 'src/patchwork_automaton/neural/experiment.py','src/patchwork_automaton/neural/compact_attention_model.py',
 'src/patchwork_automaton/neural/standard_policy.py','src/patchwork_automaton/neural/inference_processes.py',
 'src/patchwork_automaton/rl/hartford_gae.py','src/patchwork_automaton/rl/hartford_attention.py',
 'tests/test_gae_advantages.py','tests/test_hartford_gae_fork.py',
 'tests/test_compact_attention.py','tests/test_hartford_attention_fork.py',
 'tests/test_hartford_attention_evaluation.py','tests/test_hartford_attention_orchestration.py')

REMOTE=r'''
import base64,fcntl,hashlib,io,json,os,shlex,shutil,subprocess,sys,tarfile
from pathlib import Path
s=json.load(sys.stdin);old=s['previous'];base=Path(s['base']);project=base/'project-v1'
if base.exists():raise FileExistsError('Inspect existing experiment rather than overwrite')
if shutil.disk_usage(base.parent).free<32*1024**3:raise RuntimeError('Disk admission')
if int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))<1536*1024:raise RuntimeError('Physical memory admission')
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if b'examples.train_hartford_ppo' in p.read_bytes().split(b'\0'):raise RuntimeError('Owned learner remains active')
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
if read(Path(old['guard'])/'guard-status.json').get('guard_exit_code')!=0:raise ValueError('Original guard did not exit normally')
preserved=dict(old['preserved_files'])
preserved.update({str(Path(old['project'])/k):v for k,v in old['source_hashes'].items()})
for name in ('control','diverse'):
 root=Path(old['arms'][name]['output']);report=read(root/'report.json')
 if report['status']!='complete' or report['completed_games']!=50000:raise ValueError('Original training incomplete')
 for n,pins in report['checkpoints'].items():
  for fn,digest in pins.items():preserved[str(root/'checkpoints'/('round-'+n.zfill(4))/fn)]=digest
 for row in report['rounds']:preserved[row['games_file']]=row['games_sha256']
 for fn in ('report.json','manifest.json','progress.json','checkpoints/latest.json'):preserved[str(root/fn)]=sha(root/fn)
 preserved[str(root.parent/(name+'-audit.json'))]=sha(root.parent/(name+'-audit.json'))
 if read(root.parent/(name+'-audit.json')).get('passed') is not True:raise ValueError('Original training audit missing')
for fn in ('training-audit.json','head-to-head/manifest.json','head-to-head/summary.json'):
 path=Path(old['output'])/fn;preserved[str(path)]=sha(path)
prior=s['previous_experiment']
if s['previous_completion'].get('passed') is not True or s['previous_completion'].get('games')!=30000:raise ValueError('Prior completion audit missing')
if read(Path(prior['guard'])/'guard-status.json').get('guard_exit_code')!=0:raise ValueError('Prior guard incomplete')
preserved.update(prior['preserved_files'])
preserved.update({str(Path(prior['project'])/k):v for k,v in prior['source_hashes'].items()})
for name in ('control','gae'):
 root=Path(prior['arms'][name]['output']);report=read(root/'report.json')
 if report.get('status')!='complete' or report.get('completed_games')!=50000:raise ValueError('Prior training incomplete')
 for n,pins in report['checkpoints'].items():
  for fn,h in pins.items():preserved[str(root/'checkpoints'/('round-'+n.zfill(4))/fn)]=h
 for row in report['rounds']:preserved[row['games_file']]=row['games_sha256']
 for fn in ('report.json','manifest.json','progress.json','checkpoints/latest.json'):preserved[str(root/fn)]=sha(root/fn)
 audit=Path(prior['output'])/(name+'-audit.json')
 if read(audit).get('passed') is not True:raise ValueError('Prior training audit missing')
 preserved[str(audit)]=sha(audit)
for name,panel in prior['evaluations'].items():
 root=Path(panel['output']);summary=read(root/'summary.json')
 if summary.get('games')!=10000 or summary.get('status')!='complete':raise ValueError('Prior endpoint incomplete')
 preserved.update(read(root/'manifest.json')['files'])
 for p in root.rglob('*'):
  if p.is_file():preserved[str(p)]=sha(p)
for directory in (Path(prior['guard']),Path(prior['control']),Path(prior['output'])/'handoff-verification-recovery-v1'):
 for p in directory.rglob('*'):
  if p.is_file():preserved[str(p)]=sha(p)
for fn in ('launch.json','training-audit.json'):
 p=Path(prior['output'])/fn;preserved[str(p)]=sha(p)
for p,h in dict(preserved,**old['engine_files']).items():
 if sha(p)!=h:raise ValueError('Preserved artifact changed: '+p)
base.mkdir();project.mkdir()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(s['archive'])),mode='r:gz') as t:t.extractall(project,filter='data')
(project/'.local').mkdir(exist_ok=True);(project/'.local/direct-standard').symlink_to(Path(old['project'])/'.local/direct-standard',target_is_directory=True)
inputs=base/'inputs/diverse';parent=inputs/'checkpoints/round-0050';parent.parent.mkdir(parents=True)
original=Path(old['arms']['diverse']['output']);shutil.copytree(original/'checkpoints/round-0050',parent)
shutil.copy2(original/'report.json',inputs/'report.json')
for p in [*(parent.iterdir()),inputs/'report.json']:
 source=(original/'report.json') if p.name=='report.json' else original/'checkpoints/round-0050'/p.name
 if sha(p)!=sha(source):raise ValueError('Parent copy differs')
 preserved[str(p)]=sha(p);p.chmod(0o444)
if sha(parent/'policy.keras')!='1517a7006c61ca0c17aaa711e7fa69e68e1f6e7f500b91a3bffb94ca2a689ca6':raise ValueError('Wrong selected parent')
env=dict(old['environment']);env.update(PYTHONPATH=f'{project}/src:{project}/tests:{project}',
 PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/compact-ppo-mpl',PATCHWORK_ARENA_POLL_INFERENCE='1')
python=old['remote']['venv_python'];runenv=dict(os.environ,**env);ops=project/'scripts/hartford-attention'
source_hashes={str(p.relative_to(project)):sha(p) for p in project.rglob('*') if p.is_file() and '.local' not in p.relative_to(project).parts}
bundle={p.name:sha(p) for p in parent.iterdir()}
digest=hashlib.sha256(json.dumps(bundle,sort_keys=True,separators=(',',':')).encode()).hexdigest()
arms={}
for name,architecture in [('control','compact-identity'),('attention','compact-attention')]:
 estimator='monte-carlo'
 output=base/name
 command=[python,'-u','-m','examples.train_hartford_ppo','--architecture',architecture,
  '--fork-from',str(parent),'--fork-from-sha256',digest,'--continuation-profile','attention-ab-v1',
  '--opponent-recipe','diverse','--advantage-estimator',estimator,'--rounds','50','--output',str(output),
  '--seed','552611040000','--eval-seed','993611040000','--skip-evaluations',
  '--workers','48','--runners','2','--inference-processes','2','--opponent-inference-processes','2',
  '--compact-input-mib','512','--game-timeout','20','--update-timeout','1800']
 prep=subprocess.run(command+['--prepare-fork-only'],env=runenv,cwd=project,capture_output=True,text=True)
 (base/(name+'-prepare-stdout.log')).write_text(prep.stdout);(base/(name+'-prepare-stderr.log')).write_text(prep.stderr)
 if prep.returncode:raise RuntimeError(prep.stderr)
 arms[name]=dict(output=str(output),recipe='diverse',advantage_estimator=estimator,command=command+['--resume'],
  config=read(output/'manifest.json')['config'],initial_checkpoint_hashes={p.name:sha(p) for p in (output/'checkpoints/round-0000').iterdir()})
for fn in ('policy.keras','policy.manifest.json','optimizer.npz','critic-optimizer.npz'):
 if arms['control']['initial_checkpoint_hashes'][fn]!=bundle[fn]:raise ValueError('Control state differs')
for key in ('optimizer_steps','critic_optimizer_steps','trainer_rng_state'):
 if not read(base/'control/checkpoints/round-0000/state.json')[key]==read(base/'attention/checkpoints/round-0000/state.json')[key]==read(parent/'state.json')[key]:raise ValueError('Prepared optimizer/RNG reset')
audit_code="import json,sys; from pathlib import Path; from patchwork_automaton.neural.devices import configure_runtime; configure_runtime('cpu'); from patchwork_automaton.rl.hartford_attention import audit_transfer; s=json.load(sys.stdin); print(json.dumps(audit_transfer(Path(s['checkpoint']),s['config'])))"
for name,arm in arms.items():
 audited=subprocess.run([python,'-c',audit_code],input=json.dumps(dict(checkpoint=str(base/name/'checkpoints/round-0000'),config=arm['config'])),env=dict(runenv,CUDA_VISIBLE_DEVICES='-1'),cwd=project,text=True,capture_output=True)
 if audited.returncode:raise RuntimeError(audited.stderr)
 arm['initial_transfer_audit']=json.loads(audited.stdout)
guard=base/'run-guard-v1';control=base/'run-launch-v1';control.mkdir()
record=dict(status='prepared',remote=old['remote'],project=str(project),output=str(base),remote_launch=str(base/'launch.json'),
 source_hashes=source_hashes,engine=old['engine'],engine_files=old['engine_files'],preserved_files=preserved,
 environment=env,arms=arms,guard=str(guard),control=str(control),training_audit=str(base/'training-audit.json'),
 evaluation=dict(output=str(base/'head-to-head'),script=str(ops/'evaluate.py'),guard=str(guard),
  seed=562611040000,games=10000,workers=48,runners=2,inference_processes=2,opponent_inference_processes=2,
  game_timeout=20,max_turns=50,max_decisions=6000),
 parent_policy_sha256=bundle['policy.keras'],parent_bundle_sha256=digest,
 collection_games=100000,training_games=80000,holdout_games=20000,final_evaluation_games=30000,
 architecture_protocol=dict(control='compact-identity-standard-v2',attention='compact-attention-standard-v1',
  initialization='Exact inherited function, Adam slots and trainer RNG; zero output attention heads and zero new Adam slots',
  advantage_estimator='monte-carlo',critic='unchanged terminal outcome',
  normalization='training choices only; unchanged floor',rules=False,lookahead=False,intermediate_evaluations=0),
 execution='Sequential matched 50K arms; same inherited full training state and diverse opponents',
 git_commit=s['git_commit'],source_overlay_sha256=s['overlay_hashes'],session='hartford-identity-attention-ab')
panels={}
for name,focal,opponent,seed,index in [('head-to-head','attention','control',562611040000,0),('control-vs-parent','control','parent',572611040000,10000),('attention-vs-parent','attention','parent',582611040000,20000)]:
 panels[name]=dict(record['evaluation'],output=str(base/name),focal=focal,opponent=opponent,seed=seed,game_index_base=index)
record['evaluations']=panels;record['evaluation']=panels['head-to-head']
record['acceptance_seed']=592611040000
record['previous_experiment']=s['previous_experiment']['output']
record['previous_completion_audit_sha256']=s['previous_completion_sha256']
command=[python,'-u',str(ops/'run_suite.py'),'--launch',str(base/'launch.json')];write(control/'command.json',command)
supervised=[python,'-u',str(project/'scripts/guard-hartford-run.py'),'--root',str(guard),
 '--command',str(control/'command.json'),'--cwd',str(project),'--min-available-mib','1536',
 '--memory-grace-seconds','5','--keep-windows-awake','--powershell','/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
shell=['#!/bin/bash','set -euo pipefail','source '+shlex.quote(old['remote']['environment_source'])]
shell+=['export '+k+'='+shlex.quote(v) for k,v in env.items()]
shell+=['cd '+shlex.quote(str(project)),'exec '+shlex.join(supervised)]
(control/'launch.sh').write_text('\n'.join(shell)+'\n')
subprocess.run(['/bin/bash','-n',str(control/'launch.sh')],check=True)
record.update(launcher=str(control/'launch.sh'),supervisor_argv=supervised,command_argv=command)
record['remote']=dict(record['remote'],working_directory=str(project),environment_overrides=env)
write(base/'launch.json',record)
for name,h in source_hashes.items():
 p=project/name
 if sha(p)!=h:raise ValueError('Staged source differs')
 p.chmod(0o444)
for p,h in preserved.items():
 if sha(p)!=h:raise ValueError('Preserved artifact changed after preparation')
print(json.dumps(record))
'''

def main():
    import hashlib
    previous=json.loads(PREVIOUS.read_text())
    files={}
    original=HERE.parent/'hartford-identity-inputs-2026-11-02/preservation/frozen-source.tar.gz'
    with tarfile.open(original,'r:gz') as archive:
        for item in archive.getmembers():
            if item.isfile():files[item.name]=archive.extractfile(item).read()
    # Read committed Python from Git, avoiding unrelated edits in this workspace.
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tracked=subprocess.check_output(['git','archive',commit],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(tracked)) as archive:
        for item in archive.getmembers():
            if item.isfile() and item.name.endswith('.py'):files[item.name]=archive.extractfile(item).read()
    for name in OVERLAYS:files[name]=(ROOT/name).read_bytes()
    for path in HERE.glob('*.py'):files['scripts/hartford-attention/'+path.name]=path.read_bytes()
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w:gz') as archive:
        for name,data in sorted(files.items()):
            item=tarfile.TarInfo(name);item.size=len(data);item.mode=0o644
            archive.addfile(item,io.BytesIO(data))
    prior=HERE.parent/'hartford-identity-gae99-ab-2026-11-04'
    completion=(prior/'endpoint-completion-audit.json').read_bytes()
    payload=dict(previous=previous,previous_experiment=json.loads((prior/'launch.json').read_text()),
        previous_completion=json.loads(completion),previous_completion_sha256=hashlib.sha256(completion).hexdigest(),
        base=REMOTE_BASE,archive=base64.b64encode(stream.getvalue()).decode(),
        git_commit=commit,overlay_hashes={name:hashlib.sha256(files[name]).hexdigest() for name in OVERLAYS})
    result=subprocess.run(previous['remote']['ssh_argv_prefix']+[shlex.join(['python3','-c',REMOTE])],
        input=json.dumps(payload),text=True,capture_output=True,timeout=600)
    (HERE/'prepare-stdout.log').write_text(result.stdout);(HERE/'prepare-stderr.log').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    record=json.loads(result.stdout);(HERE/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('status','project','output','collection_games','final_evaluation_games')}))

if __name__=='__main__':main()
