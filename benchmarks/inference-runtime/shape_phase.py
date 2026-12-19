"""One full-model playback phase with inference batch-shape instrumentation."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import time
from parity import initialize, save, sha


async def run(a):
    from examples.train_standard_ppo import source_hashes
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_ppo import schedule, validate_collection
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    from tensorflow.python.util import _pywrap_util_port
    import tensorflow as tf
    if os.environ.get('TF_ENABLE_ONEDNN_OPTS') != a.onednn:
        raise RuntimeError('The runtime setting must be specified before importing TensorFlow')
    onednn_enabled = bool(_pywrap_util_port.IsMklEnabled())
    if onednn_enabled != (a.onednn == '1'):
        raise RuntimeError('TensorFlow did not report the requested oneDNN setting')
    output=a.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'trajectories').mkdir(); (output/'diagnostics').mkdir()
    checkpoint=a.checkpoint.resolve(strict=True); checkpoint_sha=sha(checkpoint)
    sources=source_hashes(); direct=os.environ['DIRECT_STANDARD_LIBRARY']
    cfg=dict(phase=a.label,pair=a.pair,onednn=a.onednn,onednn_runtime=onednn_enabled,
        tensorflow_version=tf.__version__,checkpoint_sha256=checkpoint_sha,source_sha256=sources,
        native_library_sha256=sha(Path(direct)),driver_sha256=sha(Path(__file__)),
        seed=a.seed,games_requested=a.games,workers=48,runners=2,learner_replicas=2,
        opponent_replicas=2,cpu_intra_threads=1,learning_updates=False)
    configure_runtime('cpu',hide_gpu=True)
    with device_scope('cpu'): model=StandardPolicy.load(checkpoint).model
    model_digest=weights_digest(model.get_weights());cfg['weights_sha256']=model_digest
    cs=[StandardSelfplayCollector(model,model,workers=24,inference_processes=1,
        opponent_inference_processes=1) for _ in range(2)]
    from shape_replica import ShapeInferenceGroup
    for c in cs:
        c.replicas=tuple(ShapeInferenceGroup(c.connections[role],replicas=1,device='cpu') for role in (0,1))
        c.pool._initializer=initialize
        c.pool._initargs=(*c.pool._initargs,True)
    jobs=schedule(1000,seed=a.seed,round_id=a.pair)[:a.games]
    warm=schedule(240,seed=a.seed+1000000+a.pair*10000,round_id=1)[:48]
    for game in jobs+warm:
        game.update(opponent_kind='frozen_neural',opponent_version=250,opponent_checkpoint_sha256=checkpoint_sha)
    rows=[]
    try:
        await asyncio.gather(*(c.start(version=250,opponent_version=250) for c in cs))
        if any(c.policy_digest!=model_digest or c.opponent_digest!=model_digest for c in cs):
            raise RuntimeError('Replica weights mismatch')
        async def batch(games,callback=None):
            await asyncio.gather(*(c.run_schedule([dict(seed=g['seed'],index=g['index'],game=g) for g in games[i::2]],
                progress=callback,game_runner='standard_ppo',output=output/'trajectories',
                diagnostics=output/'diagnostics',game_timeout=60,max_turns=50,
                opponent_version=250,opponent_sha256=checkpoint_sha,greedy=False)
                for i,c in enumerate(cs)))
        await batch(warm)
        before=[c.stats() for c in cs]
        for item in before:
            for role in ('learner','opponent'):
                for replica in item[role]['replicas']:
                    if replica['intra_op_threads']!=1 or replica['visible_gpus'] or 'value' not in replica['output_placements']:
                        raise RuntimeError('Unexpected replica configuration or missing value')
        start=time.perf_counter(); cpu=time.process_time()
        with (output/'games.jsonl').open('w') as stream:
            def progress(row):
                rows.append(row)
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                if len(rows)%100==0:
                    stream.flush()
                    save(output/'progress.json',dict(completed=len(rows),total=len(jobs),seconds=time.perf_counter()-start))
            await batch(jobs,progress)
        elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu
        validate_collection(rows,jobs,250)
        after=[c.stats() for c in cs]
        result=dict(**cfg,status='complete',games=len(rows),wall_seconds=elapsed,
            games_per_minute=60*len(rows)/elapsed,decisions=sum(r['decisions'] for r in rows),
            outcomes=dict(Counter(r['status'] for r in rows)),
            coordinator_cpu_seconds=cpu,replica_before=before,replica_after=after)
        for role in ('learner','opponent'):
            for key in ('replica_cpu_seconds','inference_seconds','requests','calls'):
                result[role+'_'+key]=sum(b[role][key]-x[role][key] for x,b in zip(before,after))
        if sha(checkpoint)!=checkpoint_sha or source_hashes()!=sources or sha(Path(direct))!=cfg['native_library_sha256']:
            raise RuntimeError('Checkpoint, source or native library changed')
        save(output/'summary.json',result)
        print(json.dumps(dict(event='phase_complete',pair=a.pair,phase=a.label,onednn=a.onednn,
            games=len(rows),wall_seconds=elapsed,games_per_minute=result['games_per_minute'],outcomes=result['outcomes'])),flush=True)
    finally:
        await asyncio.gather(*(c.close() for c in cs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--pair',type=int,required=True)
    p.add_argument('--games',type=int,required=True);p.add_argument('--label',choices=('baseline','onednn'),required=True)
    p.add_argument('--onednn',choices=('0','1'),required=True)
    a=p.parse_args()
    if not 48<=a.games<=1000: p.error('Expected 48 to 1000 games')
    asyncio.run(run(a))
if __name__=='__main__':main()
