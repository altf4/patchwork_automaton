"""Matched frozen-game benchmark: 2+2 versus 2+4 inference processes."""
import asyncio
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import time


def cpu_ticks():
    return list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))


async def main():
    import keras
    from examples import train_hartford_ppo as driver
    from examples.train_rustmage import place_trainer
    from patchwork_automaton.neural.batching import model_example_batch
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    root=Path('/home/altf4/benchmarks/hartford-compact-ppo-20261101')
    production=root/'run-v3';out=root/'inference-capacity-v2';out.mkdir(exist_ok=False)
    guard=root/'run-guard-v3/guard-status.json'
    assert json.loads(guard.read_text())['status']=='stopped'
    report=json.loads((production/'report.json').read_text());boundary=max(map(int,report['checkpoints']));number=boundary+1
    assert boundary==9
    def protected():
        files=[production/'manifest.json',production/'report.json',production/'progress.json']
        files+=list((production/'checkpoints').rglob('*'))
        files+=list((production/'rollouts'/f'round-{number:04d}'/'results').glob('*.json'))
        return {str(p):driver.sha256(p) for p in files if p.is_file()}
    protected_before=protected();configure_runtime('gpu')
    with device_scope('gpu'):
        model,trainer,_=load_checkpoint(production/'checkpoints',policy_type=StandardPolicy)
        place_trainer(trainer,'gpu')
    state_before=driver.training_state(model,trainer)
    with device_scope('cpu'):
        opponent=keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(model))
        opponent(model_example_batch(opponent));opponent.set_weights(model.get_weights())
    planned=driver.training_schedule(tuple(driver.HARTFORD_DECKS),round_id=number,seed=report['config']['seed'])
    weights={}
    for n in sorted({g['opponent_version'] for g in planned}):
        checkpoint=production/'checkpoints'/f'round-{n:04d}'
        assert driver.checkpoint_hashes(checkpoint)==report['checkpoints'][str(n)]
        with device_scope('cpu'):loaded=StandardPolicy.load(checkpoint/'policy.keras').model;weights[n]=loaded.get_weights()
        del loaded
        digest=driver.sha256(checkpoint/'policy.keras')
        for game in planned:
            if game['opponent_version']==n:game['opponent_checkpoint_sha256']=digest
    weight_digests={n:weights_digest(w) for n,w in weights.items()}
    schedule_digest=__import__('hashlib').sha256(json.dumps(planned,sort_keys=True).encode()).hexdigest()
    results=[];reclaimer=HostMemoryReclaimer()
    # Two matched rounds, with fresh worker/inference processes for each arm.
    for name,opponent_processes in (('candidate-2+4',4),('baseline-2+2',2)):
        directory=out/name;directory.mkdir();collectors=[];samples=[];sample_running=True
        def progress(phase,**values):
            event=dict(arm=name,phase=phase,**values);driver.atomic_json(out/'progress.json',event);print(json.dumps(event),flush=True)
        async def sample():
            while sample_running:
                samples.append(dict(elapsed_seconds=time.monotonic()-started,cpu=cpu_ticks(),
                    completed=len(list((directory/'rollouts/results').glob('*.json'))),
                    available_memory_bytes=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024))
                await asyncio.sleep(2)
        async def pin_many(numbers):
            assert set(numbers)==set(weights)
            collectors.extend(StandardSelfplayCollector(model,opponent,workers=24,inference_processes=1,
                opponent_inference_processes=opponent_processes//2) for _ in range(2))
            await driver.settle_all(c.start(version=boundary,opponent_weights=weights) for c in collectors)
            return weight_digests
        async def forbidden(number):raise AssertionError('Serial checkpoint dispatch is forbidden')
        reclaimer.release('before_'+name);started=time.monotonic();start_cpu=cpu_ticks();watcher=asyncio.create_task(sample())
        try:
            progress('starting',game_workers=48,learner_inference_processes=2,opponent_inference_processes=opponent_processes)
            rows=await driver.collect_round(planned=planned,number=number,directory=directory/'rollouts',collectors=collectors,
                pin_opponent=forbidden,pin_opponents=pin_many,game_timeout=20,progress=progress)
            elapsed=time.monotonic()-started;end_cpu=cpu_ticks();inference=[c.stats() for c in collectors]
            assert len(rows)==1000 and Counter(r['opponent_version'] for r in rows)=={9:700,8:100,7:100,6:100}
            assert all(r['status'] in ('win','loss','draw') for r in rows)
            assert all(r['seconds']<21 for r in rows)
            assert sum(len(c['learner']['replicas']) for c in inference)==2
            assert sum(len(c['opponent']['replicas']) for c in inference)==opponent_processes
            delta=[b-a for a,b in zip(start_cpu,end_cpu)]
            result=dict(arm=name,games=1000,collection_seconds=elapsed,games_per_minute=60000/elapsed,
                cpu_busy_percent=100*(1-(delta[3]+delta[4])/sum(delta)),game_workers=48,collectors=2,
                learner_inference_processes=2,opponent_inference_processes=opponent_processes,schedule_sha256=schedule_digest,
                opponent_games=dict(Counter(r['opponent_version'] for r in rows)),
                adjudications=dict(Counter(r.get('reason') for r in rows if r.get('adjudicated'))),
                decisions=sum(r['decisions'] for r in rows),inference=inference,samples=samples)
            driver.atomic_json(directory/'games.json',rows);driver.atomic_json(directory/'report.json',result)
            results.append(result);progress('arm_complete',games_per_minute=result['games_per_minute'],collection_seconds=elapsed)
        finally:
            sample_running=False;watcher.cancel()
            try:await watcher
            except asyncio.CancelledError:pass
            await driver.quiesce_collectors(collectors)
        assert driver.training_state(model,trainer)==state_before
        reclaimer.release('after_'+name)
    assert protected()==protected_before
    assert json.loads(guard.read_text())['status']=='stopped'
    result=dict(status='complete',results=results,production_files_unchanged=True,production_still_paused=True,
        model_optimizers_rng_unchanged=True,speed_ratio=next(r['games_per_minute'] for r in results if r['opponent_inference_processes']==4)/next(r['games_per_minute'] for r in results if r['opponent_inference_processes']==2),
        source=driver.source_manifest(),checkpoints=report['checkpoints'],schedule_sha256=schedule_digest)
    driver.atomic_json(out/'report.json',result)
    driver.atomic_json(out/'progress.json',dict(phase='complete',speed_ratio=result['speed_ratio']))
    print(json.dumps(dict(phase='complete',speed_ratio=result['speed_ratio'])),flush=True)


if __name__=='__main__':asyncio.run(main())
