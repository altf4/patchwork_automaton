"""Repeated matched CPU-versus-GPU inference self-play throughput comparison.

Runs alternating configurations on identical 1,000-game schedules. No model
training occurs. Each phase has fresh, separately warmed workers and replicas.
"""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
import subprocess

os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('PATCHWORK_OBSERVATION_PIPELINE', 'python')
os.environ.setdefault('PATCHWORK_ROLLOUT_STORAGE', 'pickle')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def save(path, data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def compare(a,b):
    fields=('index','seed','status','winner_seat','decisions','turn','final_life','actions')
    first={r['index']:r for r in a}; second={r['index']:r for r in b}
    if set(first)!=set(second): raise ValueError('Matched schedules differ')
    differing=[i for i in first if any(first[i].get(k)!=second[i].get(k) for k in fields)]
    return dict(games=len(first),matching=len(first)-len(differing),
                differing_indices=differing, fields=list(fields))


async def run(args):
    from examples.train_standard_ppo import source_hashes
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_ppo import schedule, validate_collection
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    root=args.output.resolve(); root.mkdir(parents=True,exist_ok=False)
    checkpoint=args.checkpoint.resolve(strict=True); checkpoint_sha=sha(checkpoint)
    sources=source_hashes()
    manifest=dict(status='running', checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
        source_sha256=sources, driver_sha256=sha(Path(__file__)), games_per_phase=args.games_per_phase,
        pairs=args.pairs, seed=args.seed, workers=48, runners=2, opponent_replicas=2,
        configurations={'cpu': 'cpu', 'gpu': 'gpu'},
        phase_order=['cpu-gpu' if i%2 else 'gpu-cpu' for i in range(1,args.pairs+1)], cpu_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),None),
        logical_cpus=os.cpu_count(), phases=[], comparisons=[])
    save(root/'manifest.json',manifest)
    # Hide GPUs from the coordinator without changing CUDA_VISIBLE_DEVICES,
    # so spawned GPU inference replicas still inherit GPU visibility.
    configure_runtime('cpu')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    with device_scope('cpu'): model=StandardPolicy.load(checkpoint).model
    model_digest=weights_digest(model.get_weights())

    async def phase(label, device, jobs, run_number):
        out=root/f'pair-{run_number:02d}'/label; out.mkdir(parents=True)
        (out/'trajectories').mkdir(); (out/'diagnostics').mkdir()
        cs=[StandardSelfplayCollector(model,model,workers=24,inference_processes=1,
            opponent_inference_processes=1) for _ in range(2)]
        for collector in cs:
            for group in collector.replicas:
                group.device = '/GPU:0' if device == 'gpu' else '/CPU:0'
        rows=[]
        try:
            await asyncio.gather(*(c.start(version=250,opponent_version=250) for c in cs))
            if any(c.policy_digest!=model_digest or c.opponent_digest!=model_digest for c in cs):
                raise RuntimeError('Inference replica weights mismatch')
            async def batch(games, callback=None):
                await asyncio.gather(*(c.run_schedule([dict(seed=g['seed'],index=g['index'],game=g) for g in games[i::2]],
                    progress=callback,game_runner='standard_ppo',output=out/'trajectories',
                    diagnostics=out/'diagnostics',game_timeout=60,max_turns=50,
                    opponent_version=250,opponent_sha256=checkpoint_sha,greedy=False)
                    for i,c in enumerate(cs)))
            warm=schedule(240,seed=args.seed+1000000+run_number*10000,round_id=1)[:48]
            for game in warm:
                game.update(opponent_kind='frozen_neural',opponent_version=250,opponent_checkpoint_sha256=checkpoint_sha)
            await batch(warm)
            before=[c.stats() for c in cs]
            # Sample physical GPU utilization/memory once a second for both arms.
            sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
                '--format=csv,noheader,nounits','--loop-ms=1000','-f',str(out/'gpu.csv')],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            start=time.perf_counter(); coord=time.process_time()
            with (out/'games.jsonl').open('w') as stream:
                def progress(row):
                    rows.append(row)
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    if len(rows)%100==0:
                        stream.flush()
                        save(root/'progress.json',dict(pair=run_number,configuration=label,
                            completed=len(rows),total=len(jobs),seconds=time.perf_counter()-start))
                await batch(jobs,progress)
            elapsed=time.perf_counter()-start; coord=time.process_time()-coord
            sampler.terminate(); sampler.wait(timeout=10)
            validate_collection(rows,jobs,250)
            after=[c.stats() for c in cs]
            result=dict(pair=run_number,configuration=label,games=len(rows),wall_seconds=elapsed,
                games_per_minute=60*len(rows)/elapsed,decisions=sum(r['decisions'] for r in rows),
                outcomes=dict(Counter(r['status'] for r in rows)),
                draw_reasons=dict(Counter(r.get('reason') for r in rows if r['status']=='draw')),
                parent_worker_cpu_seconds=sum(r['worker_cpu_seconds'] for r in rows),coordinator_cpu_seconds=coord,
                replica_before=before,replica_after=after)
            for role in ('learner','opponent'):
                for key in ('replica_cpu_seconds','inference_seconds','requests','calls'):
                    result[role+'_'+key]=sum(b[role][key]-a[role][key] for a,b in zip(before,after))
                requests=result[role+'_requests']
                result[role+'_mean_queue_ms']=sum(b[role]['requests']*b[role]['mean_queue_ms']-
                    a[role]['requests']*a[role]['mean_queue_ms'] for a,b in zip(before,after))/max(requests,1)
            save(out/'summary.json',result)
            print(json.dumps(dict(event='phase_complete',pair=run_number,configuration=label,
                wall_seconds=elapsed,games_per_minute=result['games_per_minute'],outcomes=result['outcomes'])),flush=True)
            return rows,result
        finally:
            if 'sampler' in locals() and sampler.poll() is None:
                sampler.terminate(); sampler.wait(timeout=10)
            await asyncio.gather(*(c.close() for c in cs))

    try:
        for run_number in range(1,args.pairs+1):
            jobs=schedule(1000,seed=args.seed,round_id=run_number)[:args.games_per_phase]
            for game in jobs:
                game.update(opponent_kind='frozen_neural',opponent_version=250,opponent_checkpoint_sha256=checkpoint_sha)
            labels=('cpu','gpu') if run_number%2 else ('gpu','cpu')
            rows={}; results={}
            for label in labels:
                rows[label],results[label]=await phase(label,manifest['configurations'][label],jobs,run_number)
                manifest['phases'].append(results[label]); save(root/'manifest.json',manifest)
            parity=compare(rows['cpu'],rows['gpu'])
            manifest['comparisons'].append(dict(pair=run_number,**parity))
            save(root/'manifest.json',manifest)
        if sha(checkpoint)!=checkpoint_sha or source_hashes()!=sources:
            raise RuntimeError('Frozen checkpoint or source changed')
        manifest['status']='complete';save(root/'manifest.json',manifest)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        save(root/'manifest.json',manifest);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=982610310000);p.add_argument('--pairs',type=int,default=4)
    p.add_argument('--games-per-phase',type=int,default=1000)
    a=p.parse_args()
    if a.pairs not in (1,2,4) or not 48 <= a.games_per_phase <= 1000:
        p.error('Use one, two, or four pairs, with 48–1000 games per phase')
    asyncio.run(run(a))
if __name__=='__main__':main()
