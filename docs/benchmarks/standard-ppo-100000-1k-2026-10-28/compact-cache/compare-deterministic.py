"""Compare private dense/compact replays using predeclared GPU tolerances."""
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path('/home/altf4/benchmarks/standard-ppo-100000-1k-20261028/optimization')
TOLERANCE=dict(atol=2e-5,rtol=2e-4)
dense=json.loads((ROOT/'dense-deterministic/result.json').read_text())
compact=json.loads((ROOT/'compact-deterministic/result.json').read_text())
assert dense['status']==compact['status']=='complete'
assert dense['deterministic'] and compact['deterministic']
assert dense['initial']==compact['initial']
assert dense['params']==compact['params']==dict(actor=270017,critic=389953)
assert dense['final_rng']==compact['final_rng']
assert dense['production_checkpoints_unchanged'] and compact['production_checkpoints_unchanged']
assert dense['model_source_unchanged'] and compact['model_source_unchanged']
for key in ('samples','accepted_steps','rejected_epochs','optimizer_steps',
            'critic_steps','critic_optimizer_steps','early_stop'):
    assert dense['update'][key]==compact['update'][key],(key,dense['update'][key],compact['update'][key])
for key in ('loss','policy_loss','value_loss','entropy','exact_kl','max_state_kl'):
    np.testing.assert_allclose(dense['update'][key],compact['update'][key],**TOLERANCE)
def guard_trace(name):
    events=[]
    for line in (ROOT/(name+'.log')).read_text().splitlines():
        if not line.startswith('{'):continue
        row=json.loads(line).get('update',{})
        if row.get('phase')=='guard_result':events.append(row)
    return events
left_guards=guard_trace('dense-deterministic');right_guards=guard_trace('compact-deterministic')
assert len(left_guards)==len(right_guards)==10
for a,b in zip(left_guards,right_guards):
    for key in ('epoch','attempt','accepted','reasons'):assert a[key]==b[key],(key,a,b)
    for key in ('mean_kl','max_state_kl'):np.testing.assert_allclose(a[key],b[key],**TOLERANCE)
for result in (dense,compact):
    pipeline=result['update']['pipeline']
    assert pipeline['policy_cache_device_bytes']<=pipeline['policy_cache_device_budget_bytes']
    assert all(e['released'] and e['logical_bytes']<=e['budget_bytes']
               for e in pipeline['actor_epoch_cache_epochs'])
assert compact['update']['pipeline']['actor_epoch_cache_fallback_batches']==0
assert compact['update']['pipeline']['policy_cache_device_fallback_batches']==0
differences=[]
with np.load(ROOT/'dense-deterministic/final-arrays.npz') as left,np.load(ROOT/'compact-deterministic/final-arrays.npz') as right:
    assert left.files==right.files
    for key in left.files:
        a,b=left[key],right[key]
        assert a.shape==b.shape and a.dtype==b.dtype
        if a.dtype.kind in 'iu':np.testing.assert_array_equal(a,b)
        else:np.testing.assert_allclose(a,b,err_msg=key,**TOLERANCE)
        differences.append(dict(name=key,bitwise_equal=a.tobytes()==b.tobytes(),
            maximum_absolute_error=float(np.max(np.abs(a.astype(np.float64)-b))) if a.size else 0.))
result=dict(status='passed',seconds=dict(dense=dense['seconds'],compact=compact['seconds']),
    speedup=dense['seconds']/compact['seconds'],gpu_comparison_tolerances=TOLERANCE,
    identical_initial_weights_both_adams_and_rng=True,identical_final_rng=True,
    identical_accepted_and_rejected_steps=True,identical_guard_decisions=True,guard_proposals=len(left_guards),
    all_final_arrays_bitwise_equal=all(d['bitwise_equal'] for d in differences),
    maximum_final_array_absolute_error=max(d['maximum_absolute_error'] for d in differences),
    array_checks=differences,model_parameters_unchanged=compact['params'],
    production_checkpoints_unchanged=True,
    dense_pipeline=dense['update']['pipeline'],compact_pipeline=compact['update']['pipeline'],
    gpu_memory=dict(dense=dense['gpu_memory'],compact=compact['gpu_memory']),
    resources=dict(dense=dense['resources'],compact=compact['resources']))
(ROOT/'compact-deterministic-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('array_checks','dense_pipeline','compact_pipeline','resources')}))
