"""Separate guarded acceptance; never update or resume the production output."""
import asyncio
from collections import Counter
import json
from pathlib import Path
import shutil
import time


async def main():
    import keras
    from examples import train_hartford_ppo as driver
    from examples.train_rustmage import place_trainer
    from patchwork_automaton.neural.batching import model_example_batch
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    from patchwork_automaton.neural.experiment import load_checkpoint,save_checkpoint
    from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.validation import GameValidator,training_normalization
    from patchwork_automaton.rl.hartford_evaluation import evaluate_checkpoint
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    b=Path('/home/altf4/benchmarks/hartford-compact-ppo-20261101')
    production=b/'run-v3';out=b/'mixed-acceptance-v1';out.mkdir(exist_ok=False)
    guard=b/'run-guard-v3/guard-status.json'
    assert json.loads(guard.read_text())['status']=='stopped'
    report=json.loads((production/'report.json').read_text());config=dict(report['config'],collection_mode='mixed-frozen-opponents-v1',game_timeout=20)
    boundary=max(map(int,report['checkpoints']));number=boundary+1
    def production_hashes():
        files=[production/'manifest.json',production/'report.json',production/'progress.json']
        files+=list((production/'checkpoints').rglob('*'))
        files+=list((production/'rollouts'/f'round-{number:04d}'/'results').glob('*.json'))
        return {str(p):driver.sha256(p) for p in files if p.is_file()}
    untouched=production_hashes()
    configure_runtime('gpu')
    with device_scope('gpu'):
        model,trainer,state=load_checkpoint(production/'checkpoints',policy_type=StandardPolicy)
        place_trainer(trainer,'gpu')
    before=driver.training_state(model,trainer)
    initial_actor_steps=int(trainer.optimizer.iterations);initial_critic_steps=int(trainer.critic_optimizer.iterations)
    with device_scope('cpu'):
        opponent=keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(model))
        opponent(model_example_batch(opponent));opponent.set_weights(model.get_weights())
    def checkpoint(n):
        p=production/'checkpoints'/f'round-{n:04d}'
        assert driver.checkpoint_hashes(p)==report['checkpoints'][str(n)]
        return p/'policy.keras'
    planned=driver.training_schedule(tuple(driver.HARTFORD_DECKS),round_id=number,seed=config['seed'])
    for game in planned:game['opponent_checkpoint_sha256']=driver.sha256(checkpoint(game['opponent_version']))
    collectors=[]
    def progress(phase,**values):
        event=dict(round=number,phase=phase,**values);driver.atomic_json(out/'progress.json',event);print(json.dumps(event),flush=True)
    async def pin_many(numbers):
        weights={}
        for n in numbers:
            with device_scope('cpu'):loaded=StandardPolicy.load(checkpoint(n)).model;weights[n]=loaded.get_weights()
            del loaded
        digests={n:weights_digest(w) for n,w in weights.items()}
        collectors.extend(StandardSelfplayCollector(model,opponent,workers=24,inference_processes=1,opponent_inference_processes=1) for _ in range(2))
        await driver.settle_all(c.start(version=boundary,opponent_weights=weights) for c in collectors)
        return digests
    async def forbidden(number):raise AssertionError('Serial opponent switching is forbidden')
    reclaimer=HostMemoryReclaimer()
    try:
        started=time.monotonic()
        rows=await driver.collect_round(planned=planned,number=number,directory=out/'rollouts',collectors=collectors,
            pin_opponent=forbidden,pin_opponents=pin_many,game_timeout=20,progress=progress)
        collection_seconds=time.monotonic()-started;inference=[c.stats() for c in collectors]
        for c in collectors:
            assert c.replicas[1].version_digests.keys()=={boundary,boundary-1,boundary-2,boundary-3}
            for replica in c.stats()['opponent']['replicas']:
                assert all(s['requests']>0 for s in replica['version_stats'].values())
        await driver.quiesce_collectors(collectors);reclaimer.release('after_collection')
        assert driver.training_state(model,trainer)==before
        assert Counter(x['opponent_version'] for x in rows)=={boundary:700,boundary-1:100,boundary-2:100,boundary-3:100}
        assert all(x['status'] in ('win','loss','draw') for x in rows)
        assert max(x['seconds'] for x in rows)<21
        reproduction=driver.verify_behavior(model,rows)
        training=[x for x in rows if x['partition']=='training'];heldout=[x for x in rows if x['partition']=='validation']
        norm=training_normalization(training,config['advantage_scale_floor'])
        trainer.progress_callback=lambda event:progress('gpu_update',update=event)
        started=time.monotonic();update=await asyncio.to_thread(trainer.update_files,[t for row in training for t in row['trajectories']]);update_seconds=time.monotonic()-started
        reclaimer.release('after_update');updated=driver.training_state(model,trainer)
        with device_scope('cpu'):
            validation_model=keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(model));validation_model(model_example_batch(validation_model))
            validation_model.set_weights(model.get_weights());validator=GameValidator(validation_model,batch_size=512)
        def validate():
            with device_scope('cpu'):return validator.evaluate(heldout,norm)
        validation=await asyncio.to_thread(validate);assert driver.training_state(model,trainer)==updated
        saved=save_checkpoint(out/'checkpoints',model,trainer,dict(round=number,config=config),policy_type=StandardPolicy)
        with device_scope('gpu'):restored,restored_trainer,_=load_checkpoint(out/'checkpoints',policy_type=StandardPolicy)
        assert driver.training_state(restored,restored_trainer)==updated
        del restored,restored_trainer;reclaimer.release('after_validation')
        paths={number:saved/'policy.keras',**{n:checkpoint(n) for n in (boundary,boundary-1,boundary-2)}}
        started=time.monotonic();evaluation=await evaluate_checkpoint(model=model,checkpoint_round=number,checkpoint_paths=paths,
            output=out/'evaluation',deck_ids=tuple(driver.HARTFORD_DECKS),seed=config['eval_seed'],games_per_cell=4,
            workers=48,runners=2,inference_processes=2,opponent_inference_processes=2,game_timeout=20,
            mixed_opponents=True,source_manifest=dict(source=driver.source_manifest()),progress=lambda event:progress('evaluation',event=event))
        evaluation_seconds=time.monotonic()-started
        assert evaluation['aggregate']['games']==1200 and evaluation['complete']
        assert driver.training_state(model,trainer)==updated
        # Validate the real paused-run amendment on an independent metadata and
        # checkpoint copy; trajectory paths remain read-only references.
        copy=out/'adoption-copy';copy.mkdir()
        for name in ('manifest.json','report.json'):shutil.copy2(production/name,copy/name)
        shutil.copytree(production/'checkpoints',copy/'checkpoints')
        directory=production/'rollouts'/f'round-{number:04d}';target=copy/'rollouts'/directory.name;target.mkdir(parents=True)
        shutil.copy2(directory/'schedule.json',target/'schedule.json');shutil.copytree(directory/'results',target/'results')
        pins=dict(source=driver.source_manifest(),readiness=driver.hartford_preflight())
        amendment=driver.adopt_collection_policy(copy,b/'project-v3',guard,config,pins)
        amended=json.loads((copy/'report.json').read_text())
        assert driver.restore_history(amended,copy/'checkpoints',config)==boundary
        assert {str(n):driver.checkpoint_hashes(copy/'checkpoints'/f'round-{n:04d}') for n in range(boundary+1)}==report['checkpoints']
        assert production_hashes()==untouched
        result=dict(status='passed',source=driver.source_manifest(),round=number,collection_seconds=collection_seconds,
            update_seconds=update_seconds,evaluation_seconds=evaluation_seconds,game_timeout=20,
            opponent_games=dict(Counter(x['opponent_version'] for x in rows)),training_games=len(training),holdout_games=len(heldout),
            max_game_seconds=max(x['seconds'] for x in rows),adjudications=dict(Counter(x.get('reason') for x in rows if x.get('adjudicated'))),
            behavior_reproduction=reproduction,collection_inference=inference,update=update,
            actor_steps_added=int(trainer.optimizer.iterations)-initial_actor_steps,critic_steps_added=int(trainer.critic_optimizer.iterations)-initial_critic_steps,
            validation=validation,evaluation=evaluation,adoption=amendment,optimizer_rng_roundtrip=True,
            production_files_unchanged=True,production_still_paused=json.loads(guard.read_text())['status']=='stopped')
        driver.atomic_json(out/'games.json',rows);driver.atomic_json(out/'report.json',result);progress('complete',status='passed')
    finally:await driver.quiesce_collectors(collectors)


if __name__=='__main__':asyncio.run(main())
