"""Read-only completion audit; no games, fitting, model mutation or replay."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Changed pinned artifact: '+path)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(value):
    if isinstance(value, dict):
        for item in value.values(): finite(item)
    elif isinstance(value, list):
        for item in value: finite(item)
    elif isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite result metric')


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        result={name:values[name] for name in values.files}
    require(all(np.isfinite(v).all() for v in result.values()), 'Nonfinite optimizer array')
    return result


def model_arrays(path):
    import h5py
    with zipfile.ZipFile(path) as archive:
        payload=archive.read('model.weights.h5')
    result={}
    with h5py.File(io.BytesIO(payload),'r') as weights:
        def visit(name,obj):
            if isinstance(obj,h5py.Dataset):result[name]=np.asarray(obj)
        weights.visititems(visit)
    require(bool(result) and all(np.isfinite(a).all() for a in result.values()), 'Empty/nonfinite model')
    return result


def equal_arrays(a,b):
    require(set(a)==set(b),'Array inventory differs')
    for key in a:np.testing.assert_array_equal(a[key],b[key])


def audit_result(launch, require_guard_exit=True):
    from collect import audit_dataset
    root=Path(launch['output']);spec=read(launch.get('spec',root/'spec.json'))
    output=Path(launch.get('learning_output',Path(launch['result_path']).parent))
    require(not Path(launch.get('failure_path',root/'failure.json')).exists(),'Preserved active failure blocks completion')
    require(not list(output.parent.rglob('*failure.json')),'Unresolved result failure')
    require(sha(launch['preservation_manifest'])==launch['preservation_sha256'],'Preservation manifest changed')
    verify(launch['operation_hashes']);verify(spec['protected_files'])
    for recovery_key in ('startup_recovery','relay_recovery','analysis_recovery'):
        if recovery_key not in launch:
            continue
        recovery=launch[recovery_key]
        require(sha(recovery['amendment'])==recovery['amendment_sha256'],'Recorded amendment changed')
        amendment=read(recovery['amendment'])
        require(sha(amendment['resolved_failure_path'])==amendment['resolved_failure_sha256'],'Original resolved failure evidence changed')
        verify(amendment['preserved_original_files'])
    require(len(list(Path(launch.get('control',root/'launch-v1')).glob('phase-*.json')))==len(launch['phases']),'Missing phase receipts')
    if require_guard_exit:
        guard=read(Path(launch['guard'])/'guard-status.json')
        require(guard['status']=='exited' and guard['child_exit_code']==guard['guard_exit_code']==0,'Guard did not exit normally')
        require(guard['limits']['min_available_mib']==1536 and guard['limits']['memory_grace_seconds']==5,'Guard changed')
    acceptance=audit_dataset(launch.get('acceptance_dataset',root/'acceptance-v1/dataset.json'),spec,acceptance=True)
    collection=audit_dataset(spec['dataset'],spec)
    result=read(launch['result_path']);prepared=read(output/'preparation.json');finite(result)
    require(result['passed'] and result['production_updates']==0 and result['status'] in ('complete','insufficient_coverage'),'Result status differs')
    require(result['dataset_sha256']==sha(spec['dataset']) and result['preparation_sha256']==sha(output/'preparation.json'),'Result provenance differs')
    require(result['replicates_per_bank']==16 and result['eta']==1.,'Label protocol differs')
    verify(result['input_hashes']);verify(prepared['input_hashes'])
    dataset=read(spec['dataset']);original={r['root_id']:r for r in dataset['roots'] if r['status']=='selected'}
    require(len(result['roots'])==len(original) and {r['root_id'] for r in result['roots']}==set(original),'Analysis omitted/duplicated roots')
    sufficient=all(result['coverage'][s]['eligible']>=60 and len(result['coverage'][s]['focal_decks'])==10 for s in ('training','validation'))
    require(sufficient==(result['status']=='complete')==prepared['sufficient_coverage'],'Coverage decision differs')
    for split in ('training','validation'):
        group=[r for r in original.values() if r['partition']==split]
        require(result['coverage'][split]==dict(attempts=100,eligible=len(group),focal_decks=sorted({r['learner_deck'] for r in group})),'Coverage denominator differs')
    require(set(result['fits'])=={'anchor','counterfactual'},'Missing or extra fit')
    parent=Path(spec['parent_checkpoint']);parent_weights=model_arrays(parent/'policy.keras')
    actor_original=arrays(parent/'optimizer.npz');critic_original=arrays(parent/'critic-optimizer.npz');parent_state=read(parent/'state.json')
    critic_keys={k for k in parent_weights if k.startswith('critic/') or '/critic/' in k}
    require(bool(critic_keys),'Cannot independently locate critic arrays')
    common=None
    for name,row in result['fits'].items():
        require(sha(output/'branches'/name/'fit.json')==result['fit_hashes'][name],'Fit record changed')
        if not sufficient:
            require(row['status']=='skipped_insufficient_coverage' and row['production_updates']==0,'Insufficient coverage still trained')
            continue
        require(row['passed'] and row['critic_exact'] and row['production_updates']==0,'Fit failed')
        require(row['epochs']==20 and row['batch_size']==32 and row['clip_norm']==1. and row['entropy_weight']==0. and not row['ppo_kl_guards'],'Fit settings changed')
        require(not row['opened_validation_outcomes'] and not row['opened_heldout_root_records'],'Fit accessed validation')
        proof=row['initial_proof'];require(proof['all_original_arrays_exact'] and proof['restored_before_custom_tracing'],'Initial state proof failed')
        if common is None:common=proof
        else:require(proof==common,'Matched fits have different initial states')
        require(proof['rng_state']==parent_state['trainer_rng_state'],'Initial RNG differs')
        require(proof['actor_iterations']==int(actor_original['v0']) and proof['critic_iterations']==int(critic_original['v0']),'Initial counters differ')
        for file,digest in proof['original_checkpoint_hashes'].items():require(sha(parent/file)==digest,'Parent checkpoint bytes differ')
        verify(row['training_input_hashes']);verify(row['final_artifacts'])
        steps=20*math.ceil(result['coverage']['training']['eligible']/32)
        require(row['actor_steps']==steps and row['actor_iterations']==proof['actor_iterations']+steps and row['critic_iterations']==proof['critic_iterations'],'Optimizer continuity differs')
        branch=output/'branches'/name;actor=arrays(branch/'actor-adam.npz');critic=arrays(branch/'critic-adam.npz')
        equal_arrays(critic,critic_original)
        require(set(actor)==set(actor_original) and int(actor['v0'])==row['actor_iterations'],'Final actor Adam inventory/counter differs')
        np.testing.assert_array_equal(actor['v1'],actor_original['v1'])
        rng=np.random.default_rng();rng.bit_generator.state=parent_state['trainer_rng_state']
        for _ in range(20):rng.permutation(result['coverage']['training']['eligible'])
        require(read(branch/'trainer-rng.json')==rng.bit_generator.state,'Final trainer RNG differs from matched orders')
        require([cp['epoch'] for cp in row['checkpoints']]==[0,1,5,10,20],'Fixed checkpoint inventory changed')
        for cp in row['checkpoints']:
            verify({cp['path']:cp['sha256'],cp['manifest_path']:cp['manifest_sha256'],cp['training_probabilities_path']:cp['training_probabilities_sha256']})
            weights=model_arrays(cp['path'])
            require(set(weights)==set(parent_weights),'Model architecture changed')
            for key in critic_keys:np.testing.assert_array_equal(weights[key],parent_weights[key])
            if cp['epoch']==0:equal_arrays(weights,parent_weights)
    for row in result['roots']:
        src=original[row['root_id']]
        for key in ('partition','learner_deck','opponent_deck','seed','actions'):require(row[key]==src[key],'Analysis root identity differs')
        q={};adjudicated=0
        for bank in ('discovery','validation'):
            scores=np.full((len(src['actions']),16),np.nan)
            for path in src['outcomes'][bank]:
                outcome=read(path);scores[outcome['action_index'],outcome['replicate']]=outcome['score'];adjudicated+=bool(outcome['adjudicated'])
            np.testing.assert_array_equal(scores,row[bank+'_scores']);q[bank]=scores.mean(axis=1)
            np.testing.assert_array_equal(q[bank],row['q_'+bank])
        p=np.asarray(src['pi0']);p=p/p.sum();target=p*(1+q['discovery']-p@q['discovery'])
        np.testing.assert_allclose(target,row['target'],rtol=0,atol=1e-14)
        np.testing.assert_allclose((target-p)@q['validation'],row['target_validation_gain'],rtol=0,atol=1e-14)
        require(row['adjudicated_outcomes']==adjudicated,'Adjudications omitted')
        if sufficient:
            gains={}
            for branch in ('anchor','counterfactual'):
                for epoch,model in row['models'][branch].items():
                    learned=np.asarray(model['probabilities']);require(np.all(learned>=0) and np.isclose(learned.sum(),1.,atol=2e-6),'Invalid fitted probability')
                    gain=(learned-p)@q['validation'];np.testing.assert_allclose(gain,model['validation_gain'],rtol=0,atol=1e-12)
                    if epoch=='20':gains[branch]=gain
            np.testing.assert_allclose(gains['counterfactual']-gains['anchor'],row['counterfactual_minus_anchor_validation_gain'],rtol=0,atol=1e-12)
    for si,split in enumerate(('training','validation')):
        rows=[r for r in result['roots'] if r['partition']==split]
        if not rows:continue
        values={'target_vs_parent':[r['target_validation_gain'] for r in rows]}
        if sufficient:
            values.update(counterfactual_vs_parent=[r['models']['counterfactual']['20']['validation_gain'] for r in rows],anchor_vs_parent=[r['models']['anchor']['20']['validation_gain'] for r in rows],counterfactual_vs_anchor=[r['counterfactual_minus_anchor_validation_gain'] for r in rows])
        for index,(name,raw) in enumerate(values.items()):
            summary=result['summaries'][split]['contrasts'][name];v=np.asarray(raw);seed=spec['bootstrap_seed']+100*si+index
            draws=np.random.default_rng(seed).integers(len(v),size=(4000,len(v)));interval=np.quantile(v[draws].mean(axis=1),[.025,.975])
            require(summary['root_games']==len(v) and summary['seed']==seed and summary['resamples']==4000,'Bootstrap unit/seed differs')
            np.testing.assert_allclose(summary['mean'],v.mean(),rtol=0,atol=1e-14);np.testing.assert_allclose(summary['ci95'],interval,rtol=0,atol=1e-14)
    return dict(status='passed',result_status=result['status'],result_sha256=sha(launch['result_path']),acceptance=acceptance,collection=collection,
        independent_target_score_interval_recomputation=True,finite_models_both_optimizers=True,exact_parent_and_critic_preservation=True,
        optimizer_and_rng_continuity=True,production_updates=0,fit_count=2 if sufficient else 0)
