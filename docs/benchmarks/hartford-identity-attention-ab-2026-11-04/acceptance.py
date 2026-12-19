"""Bounded plumbing acceptance on disjoint seeds; ephemeral updates only; no strength score."""
import argparse
import asyncio
import gc
import json
import time
import numpy as np
from pathlib import Path

from audit_training import read, sha, verify_static


async def run(launch):
    from examples import train_hartford_ppo as driver
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    from patchwork_automaton.rl.hartford_attention import audit_transfer, compatible_opponent
    from patchwork_automaton.neural.batching import record_batch
    from patchwork_automaton.neural.rollout_records import read_trajectory
    configure_runtime('gpu')
    loop=asyncio.get_running_loop()
    def tick():
        if not loop.is_closed():loop.call_later(.002,tick)
    loop.call_later(.002,tick)
    base=Path(launch['output']);output=Path(launch.get('acceptance_output',base/'acceptance-v1'))
    recovery=launch.get('acceptance_verification_recovery')
    if recovery:
        if sha(recovery['path'])!=recovery['sha256']:raise ValueError('Acceptance continuation amendment changed')
        amendment=read(recovery['path'])
        if amendment['output']!=str(output) or amendment['expected_games']!=48:raise ValueError('Wrong acceptance continuation')
        if (output/'result.json').exists():raise FileExistsError('Acceptance already finalized')
        for path,digest in amendment['collection_files'].items():
            if sha(path)!=digest:raise ValueError('Retained acceptance artifact changed: '+path)
    else:
        if output.exists():raise FileExistsError('Inspect existing acceptance evidence; never rerun implicitly')
        output.mkdir()
    verify_static(launch)
    initial={name:driver.checkpoint_hashes(Path(a['output'])/'checkpoints/round-0000') for name,a in launch['arms'].items()}
    for name,hashes in initial.items():
        if hashes!=launch['arms'][name]['initial_checkpoint_hashes']:
            raise ValueError('Prepared checkpoint differs from launch pins: '+name)
    with device_scope('gpu'):
        model,trainer,state=load_checkpoint(Path(launch['arms']['attention']['output'])/'checkpoints',policy_type=StandardPolicy)
        other,other_trainer,other_state=load_checkpoint(Path(launch['arms']['control']['output'])/'checkpoints',policy_type=StandardPolicy)
    assert_model_device(model,'gpu');assert_model_device(other,'gpu')
    before=driver.training_state(model,trainer);other_before=driver.training_state(other,other_trainer)
    transfer={name:audit_transfer(Path(arm['output'])/'checkpoints/round-0000',arm['config']) for name,arm in launch['arms'].items()}
    config=dict(launch['arms']['attention']['config'],seed=launch['acceptance_seed'])
    planned=driver.planned_training(config,1)
    script=[g for g in planned if g['opponent_kind']=='scripted']
    selected=[]
    for deck in ('mono-green-landfall','izzet-prowess','bw-lifegain'):
        for seat in (0,1):
            for start in ('P0','P1'):
                selected.append(next(g for g in script if (g['opponent_deck'],g['learner_seat'],g['starting_player'])==(deck,seat,start)))
    versions=sorted({g['opponent_version'] for g in planned if g['opponent_kind']=='frozen_neural'})
    for version in versions:
        selected.extend([g for g in planned if g['opponent_kind']=='frozen_neural' and g['opponent_version']==version][:9])
    if len(selected)!=48 or len({g['index'] for g in selected})!=48:raise ValueError('Incomplete acceptance schedule')
    paths={0:Path(launch['arms']['attention']['output'])/'checkpoints/round-0000/policy.keras'}
    paths.update({int(n):Path(v['path'])/'policy.keras' for n,v in config['fork']['external_opponents'].items()})
    for game in selected:
        if game['opponent_kind']=='frozen_neural':game['opponent_checkpoint_sha256']=sha(paths[game['opponent_version']])
    collectors=[];opponent_proofs={}
    def opponent_weights(numbers):
        weights={}
        with device_scope('cpu'):
            for number in numbers:
                original=StandardPolicy.load(paths[number]).model;proof={}
                opponent=compatible_opponent(original,config,evidence=proof)
                weights[number]=opponent.get_weights()
                opponent_proofs[str(number)]=dict(source_policy_sha256=sha(paths[number]),proof=proof,derived_weights_sha256=weights_digest(weights[number]))
        return weights,opponent
    async def pin(numbers):
        weights,opponent=opponent_weights(numbers)
        with device_scope('cpu'):
            for _ in range(2):
                collectors.append(StandardSelfplayCollector(model,opponent,workers=24,inference_processes=1,opponent_inference_processes=1))
        await driver.settle_all(c.start(version=0,opponent_weights=weights) for c in collectors)
        return {n:weights_digest(w) for n,w in weights.items()}
    try:
        started=time.monotonic()
        if recovery:
            if read(output/'collection/schedule.json')!=selected:raise ValueError('Retained schedule changed')
            retained=driver.read_collection(output/'collection',selected,0)
            if set(retained)!={g['index'] for g in selected} or len(retained)!=48:raise ValueError('Acceptance continuation requires all 48 games')
            if list((output/'collection/failures').glob('*.json')):raise ValueError('Retained acceptance includes failures')
            rows=sorted(retained.values(),key=lambda g:g['index'])
            # This branch never starts a collector or calls gameplay code.
            opponent_weights(versions)
        else:
            rows=await driver.collect_round(planned=selected,number=1,directory=output/'collection',
                collectors=collectors,pin_opponent=None,pin_opponents=pin,game_timeout=20,
                progress=lambda phase,**kw:print(json.dumps(dict(phase=phase,**kw)),flush=True))
        await driver.quiesce_collectors(collectors)
        collection_seconds=time.monotonic()-started
        reproduction=driver.verify_behavior(model,rows)
        probes=[]
        for row in rows[:16]:
            for trajectory in row['trajectories']:
                probes.append(next(iter(read_trajectory(trajectory['path']))))
        batch=record_batch(model,probes)
        numerical={}
        tolerances=amendment['tolerances'] if recovery else dict(rtol=5e-6,atol=2e-6)
        for key in ('logits','value'):
            actual=model(batch)[key].numpy();expected=other(batch)[key].numpy()
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():raise ValueError('Nonfinite transfer probe')
            np.testing.assert_allclose(actual,expected,equal_nan=False,**tolerances)
            numerical[key]=dict(max_absolute_error=float(np.max(np.abs(actual-expected))),**tolerances)
        if driver.training_state(model,trainer)!=before or driver.training_state(other,other_trainer)!=other_before:raise ValueError('Acceptance changed model/optimizer/RNG')
        trajectories=[t for row in rows if row['partition']=='training' for t in row['trajectories']]
        if not trajectories:raise ValueError('Acceptance has no training trajectories')
        updates={}
        for name,m,t in [('control',other,other_trainer),('attention',model,trainer)]:
            if t.advantage_estimator!=launch['arms'][name]['advantage_estimator']:
                raise ValueError('Restored the wrong actor estimator')
            begin=time.monotonic()
            with device_scope('gpu'):updates[name]=t.update_files(trajectories)
            updates[name]['acceptance_elapsed_seconds']=time.monotonic()-begin
            if updates[name]['critic_target']!='terminal_outcome' or t.advantage_estimator!='monte-carlo':raise ValueError('Changed learning target')
            for var in m.variables:
                if not np.isfinite(var.numpy()).all():raise ValueError('Nonfinite accepted model')
            for optimizer in (t.optimizer,t.critic_optimizer):
                for var in optimizer.variables:
                    if not np.isfinite(var.numpy()).all():raise ValueError('Nonfinite accepted optimizer')
        for name,arm in launch['arms'].items():
            if driver.checkpoint_hashes(Path(arm['output'])/'checkpoints/round-0000')!=initial[name]:raise ValueError('Prepared arm changed')
        from diagnose_representation import run as diagnose
        if 'representation_diagnostic' in launch:
            pin=launch['representation_diagnostic']
            if sha(pin['path'])!=pin['sha256']:raise ValueError('Prevalidated representation diagnostic changed')
            diagnostic=read(pin['path'])
            if diagnostic.get('passed') is not True:raise ValueError('Representation diagnostic did not pass')
            for path,digest in diagnostic['artifact_hashes_before_and_after'].items():
                if sha(path)!=digest:raise ValueError('Representation diagnostic input changed')
            target=output/'representation-diagnostic.json'
            if target.exists():raise FileExistsError('Never overwrite existing diagnostic evidence')
            target.write_bytes(Path(pin['path']).read_bytes())
        else:
            diagnostic=diagnose(launch,output/'representation-diagnostic.json')
        verify_static(launch)
        if recovery:
            for path,digest in amendment['collection_files'].items():
                if sha(path)!=digest:raise ValueError('Continuation changed a retained acceptance artifact')
        result=dict(passed=True,games=len(rows),scripted_games=12,neural_games=36,
            production_games=0,optimizer_updates='ephemeral copies only',policy_strength_evaluation=False,
            ephemeral_update_metrics=updates,
            matching_inherited_model_optimizer_rng=True,gpu_placement=True,
            transfer_audits=transfer,opponent_conversion_proofs=opponent_proofs,
            exact_inherited_parameters=True,collected_probe_numerical_equivalence=numerical,
            collection_seconds=collection_seconds if not recovery else None,
            postcollection_check_seconds=collection_seconds if recovery else None,
            reused_games=48 if recovery else 0,new_games=0 if recovery else 48,replayed_games=0,
            diagnostic_sha256=sha(output/'representation-diagnostic.json'),
            diagnostic_summary=diagnostic['arms'],
            initial_checkpoints=initial,behavior_reproduction=reproduction,
            no_production_or_parent_artifacts_changed=True)
        driver.atomic_json(output/'result.json',result);print(json.dumps(result),flush=True)
    finally:
        await driver.settle_all(c.close() for c in collectors)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',type=Path,required=True)
    asyncio.run(run(read(parser.parse_args().launch)))
