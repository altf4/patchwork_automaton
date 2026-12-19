"""Verify the preselected tolerance and preserve the read-only diagnosis."""
import json
from pathlib import Path
import shlex
import subprocess
import hashlib

root=Path(__file__).resolve().parent
launch=json.loads((root.parent/'launch.json').read_text());remote=launch['remote']
raw=json.loads((root/'stdout.json').read_text())
payload=dict(raw=raw,files={name:(root/name).read_text() for name in ('probe.py','run_remote.py','stdout.json','stderr.log')})
script="payload="+repr(payload)+"\n"+r'''
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,numpy as np
from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
configure_runtime('gpu')
from patchwork_automaton.neural.standard_policy import StandardPolicy
from patchwork_automaton.neural.batching import record_batch
from patchwork_automaton.neural.rollout_records import read_trajectory
from examples import train_hartford_ppo as driver
base=Path('/home/altf4/benchmarks/hartford-identity-attention-ab-20261104')
launch=json.loads((base/'launch.json').read_text());raw=payload['raw']
assert raw['model_source_sha256']==driver.sha256(Path(launch['project'])/'src/patchwork_automaton/neural/compact_attention_model.py')
for name,arm in launch['arms'].items():
    assert driver.checkpoint_hashes(Path(arm['output'])/'checkpoints/round-0000')==raw['initial_checkpoint_hashes'][name]
collection=Path(launch['acceptance_output'])/'collection';schedule=json.loads((collection/'schedule.json').read_text())
rows=sorted(driver.read_collection(collection,schedule,0).values(),key=lambda g:g['index']);assert len(rows)==48
inputs={str(p):driver.sha256(p) for p in collection.rglob('*') if p.is_file()}
samples=[]
for row in rows:
    for trajectory in row['trajectories']:
        seq=list(read_trajectory(trajectory['path']))
        samples.extend(seq[i] for i in sorted({0,len(seq)//2,len(seq)-1}))
tolerance=dict(rtol=5e-6,atol=2e-6)
with device_scope('gpu'):
    models={name:StandardPolicy.load(Path(arm['output'])/'checkpoints/round-0000/policy.keras').model for name,arm in launch['arms'].items()}
    for model in models.values():assert_model_device(model,'gpu')
    batch=record_batch(models['attention'],samples)
    control=models['control'](batch);attention=models['attention'](batch)
    checks={}
    for key in ('logits','value'):
        x,y=control[key].numpy(),attention[key].numpy()
        np.testing.assert_allclose(x,y,**tolerance)
        delta=np.abs(x.astype(np.float64)-y.astype(np.float64))
        checks[key]=dict(max_abs=float(delta.max(initial=0)),passed=True,
            largest_tolerance_fraction=float(np.max(delta/(tolerance['atol']+tolerance['rtol']*np.abs(y)))))
assert all(driver.sha256(p)==sha for p,sha in inputs.items())
for name,arm in launch['arms'].items():
    assert driver.checkpoint_hashes(Path(arm['output'])/'checkpoints/round-0000')==raw['initial_checkpoint_hashes'][name]
assert all(v['exact'] and v['head_zero'] for v in raw['weights'].values())
for panel in raw['deterministic_gpu'].values():
    assert all(s['max_abs']==0 for comparison in panel.values() for s in comparison.values())
for name,value in raw['comparisons'].items():
    if name.startswith('cpu_') and not name.startswith('cpu_vs_gpu'):
        assert all(v['max_abs']==0 for v in value.values())
times={}
for key in ('seconds','wall_seconds','elapsed_seconds','duration_seconds','game_seconds','decisions','turns'):
    values=[row[key] for row in rows if isinstance(row.get(key),(float,int))]
    if values:times[key]=dict(count=len(values),min=min(values),median=float(np.median(values)),p95=float(np.percentile(values,95)),max=max(values),sum=sum(values))
from collections import Counter
adjudications=Counter()
for row in rows:
    for key in ('adjudication','adjudication_reason','reason','termination','terminal_reason'):
        if row.get(key) is not None:adjudications[key+':'+str(row[key])]+=1
result=dict(raw,passed=True,source_sha256=raw['model_source_sha256'],
    initial_checkpoints=raw['initial_checkpoint_hashes'],tolerances=tolerance,tolerance_checks=checks,
    conclusion='The exact inherited model plus zero attention heads is unchanged. Nondeterministic GPU reductions account for sub-micro to few-micro output differences; deterministic GPU and CPU comparisons are exact.',
    production_determinism_changed=False,verified_at=datetime.now(timezone.utc).isoformat(),
    input_hashes=inputs,input_file_count=len(inputs),input_files_unchanged=True,
    scripts_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in payload['files'].items()},
    native_game_metrics=times,adjudication_counts=dict(adjudications),row_keys=sorted(rows[0]))
destination=base/'acceptance-numerical-diagnostic-v1'
destination.mkdir(exist_ok=False)
for name,text in payload['files'].items():(destination/name).write_text(text)
(destination/'result.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(path=str(destination/'result.json'),sha256=driver.sha256(destination/'result.json'),result=result)))
'''
command='source '+shlex.quote(remote['environment_source'])+' && cd '+shlex.quote(remote['working_directory'])
command+=' && env '+shlex.join([k+'='+str(v) for k,v in remote['environment_overrides'].items()])
command+=' '+shlex.quote(remote['venv_python'])+' -'
completed=subprocess.run(remote['ssh_argv_prefix']+['bash -c '+shlex.quote(command)],input=script,text=True,capture_output=True,timeout=180)
(root/'verification-stderr.log').write_text(completed.stderr)
if completed.returncode:
    (root/'verification-failed-stdout.log').write_text(completed.stdout)
    print(completed.stderr[-5000:]);raise SystemExit(completed.returncode)
response=json.loads(completed.stdout)
content=json.dumps(response['result'],sort_keys=True,indent=2)+'\n'
assert hashlib.sha256(content.encode()).hexdigest()==response['sha256']
(root/'result.json').write_text(content)
(root/'receipt.json').write_text(json.dumps({k:v for k,v in response.items() if k!='result'},sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(path=response['path'],sha256=response['sha256'],
    tolerance_checks=response['result']['tolerance_checks'],native_game_metrics=response['result']['native_game_metrics'],
    adjudication_counts=response['result']['adjudication_counts'],row_keys=response['result']['row_keys']),indent=2))
