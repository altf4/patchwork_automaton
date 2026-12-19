"""Read-only CP0 numerical equivalence investigation; never plays or updates."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
configure_runtime('gpu')
import tensorflow as tf
from patchwork_automaton.neural.standard_policy import StandardPolicy
from patchwork_automaton.neural.compact_attention_model import inherited_variable_pairs,assert_identity_transfer
from patchwork_automaton.neural.batching import record_batch,input_signature
from patchwork_automaton.neural.rollout_records import read_trajectory
from examples import train_hartford_ppo as driver

base=Path('/home/altf4/benchmarks/hartford-identity-attention-ab-20261104')
launch=json.loads((base/'launch.json').read_text())
assert launch['project'].endswith('/project-v2')
collection=Path(launch['acceptance_output'])/'collection'
schedule=json.loads((collection/'schedule.json').read_text())
rows=sorted(driver.read_collection(collection,schedule,0).values(),key=lambda g:g['index'])
assert len(rows)==48
initial={name:driver.checkpoint_hashes(Path(a['output'])/'checkpoints/round-0000') for name,a in launch['arms'].items()}
assert all(initial[n]==a['initial_checkpoint_hashes'] for n,a in launch['arms'].items())
probes=[];expanded=[]
for row in rows:
    for trajectory in row['trajectories']:
        samples=list(read_trajectory(trajectory['path']))
        if row in rows[:16]:probes.append(samples[0])
        expanded.extend(samples[i] for i in sorted({0,len(samples)//2,len(samples)-1}))

def outputs(model,b):
    return {k:v.numpy() for k,v in model(b,training=False).items() if k in ('logits','value')}

def difference(a,b):
    out={}
    for key in ('logits','value'):
        x,y=a[key].astype(np.float64),b[key].astype(np.float64)
        delta=np.abs(x-y)
        out[key]=dict(max_abs=float(delta.max(initial=0)),mean_abs=float(delta.mean()),
            different=int(np.count_nonzero(delta)),size=int(delta.size),
            within_behavior_tolerance=bool(np.allclose(x,y,rtol=5e-4,atol=2e-4)),
            within_tight_tolerance=bool(np.allclose(x,y,rtol=1e-5,atol=2e-6)))
    return out

models={};batches={};result=dict(schema=1,read_only=True,played_games=0,updates=0,
    tensorflow=tf.__version__,initial_checkpoint_hashes=initial,probes=len(probes),expanded_probes=len(expanded),
    collection_schedule_sha256=driver.sha256(collection/'schedule.json'),
    model_source_sha256=driver.sha256(Path(launch['project'])/'src/patchwork_automaton/neural/compact_attention_model.py'),
    comparisons={},repeats={},weights={})
for device in ('cpu','gpu'):
    models[device]={}
    with device_scope(device):
        for name in ('control','attention'):
            model=StandardPolicy.load(Path(launch['arms'][name]['output'])/'checkpoints/round-0000/policy.keras').model
            assert_model_device(model,device);models[device][name]=model
        for branch in ('actor','critic'):
            pairs=inherited_variable_pairs(models[device]['control'],models[device]['attention'],branch)
            assert all(np.array_equal(a.numpy(),b.numpy()) for a,b in pairs)
            head=getattr(models[device]['attention'],branch).attention.output_layer
            assert all(np.isfinite(v.numpy()).all() and not np.any(v.numpy()) for v in head.variables)
            result['weights'][device+'_'+branch]=dict(inherited_variables=len(pairs),exact=True,head_zero=True)
        batches[device]={'original16':record_batch(models[device]['attention'],probes),
            'expanded':record_batch(models[device]['attention'],expanded)}
    if device=='cpu':
        with device_scope('cpu'):result['transfer_proof']=assert_identity_transfer(models[device]['control'],models[device]['attention'])

snapshots={}
for device in ('cpu','gpu'):
    with device_scope(device):
        for batch_name,b in batches[device].items():
            a=outputs(models[device]['control'],b);c=outputs(models[device]['attention'],b)
            snapshots[device+'_'+batch_name]=(a,c)
            result['comparisons'][device+'_'+batch_name]=difference(a,c)
            for name,first in [('control',a),('attention',c)]:
                all_outputs=[first]+[outputs(models[device][name],b) for _ in range(31)]
                summary={}
                for key in ('logits','value'):
                    array=np.stack([o[key] for o in all_outputs])
                    summary[key]=dict(max_range=float(np.ptp(array,axis=0).max(initial=0)),
                        varying_elements=int(np.count_nonzero(np.ptp(array,axis=0))),
                        distinct_outputs=len({hashlib.sha256(o[key].tobytes()).hexdigest() for o in all_outputs}))
                result['repeats'][device+'_'+batch_name+'_'+name]=dict(repetitions=32,**summary)

for batch_name in ('original16','expanded'):
    for i,name in enumerate(('control','attention')):
        result['comparisons']['cpu_vs_gpu_'+batch_name+'_'+name]=difference(
            snapshots['cpu_'+batch_name][i],snapshots['gpu_'+batch_name][i])

# Isolate the existing GPU reduction nondeterminism in this diagnostic process.
# This changes no training setting, model, saved artifact or production command.
tf.config.experimental.enable_op_determinism()
result['deterministic_gpu']={}
with device_scope('gpu'):
    for batch_name,b in batches['gpu'].items():
        try:
            a=outputs(models['gpu']['control'],b);c=outputs(models['gpu']['attention'],b)
            result['deterministic_gpu'][batch_name]=dict(comparison=difference(a,c),
                repeated_control=difference(a,outputs(models['gpu']['control'],b)),
                repeated_attention=difference(c,outputs(models['gpu']['attention'],b)))
        except Exception as error:
            result['deterministic_gpu'][batch_name]=dict(error=repr(error))

for name,a in launch['arms'].items():
    assert driver.checkpoint_hashes(Path(a['output'])/'checkpoints/round-0000')==initial[name]
assert len(driver.read_collection(collection,schedule,0))==48
result['unchanged_checkpoint_hashes']=True;result['retained_games_validated']=48
print(json.dumps(result,sort_keys=True,indent=2))
