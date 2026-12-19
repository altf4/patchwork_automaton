"""Profile and compare readers on the 250K run's actual 64,888 decisions."""
import argparse
import cProfile
import hashlib
import io
import json
from pathlib import Path
import pstats
import statistics
import tempfile
import time
import types
import numpy as np
from patchwork_automaton.neural.packed_rollouts import NumericRollout
from patchwork_automaton.neural.rollout_records import read_trajectory
from native_reader import NativeNumericRollout,lib


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def array_hash(a):return hashlib.sha256(memoryview(a).cast('B')).digest()


def stats_diff(old,new):
    return {k:new[k]-old[k] for k in ('calls','spans','bytes','gathers','gather_seconds','worker_read_seconds','worker_copy_seconds')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'cache').mkdir();tempfile.tempdir=str(out/'cache')
    rows=sorted((json.loads(s) for s in a.games.read_text().splitlines()),key=lambda x:x['index'])
    training=[r for r in rows if r.get('partition')=='training']
    if len(rows)!=1000 or len(training)!=800 or any(r.get('behavior_version')!=250 for r in rows):
        raise ValueError('Unexpected games or behavior model')
    trajectories=[t for r in training for t in r['trajectories']]
    input_sha={t['path']:sha(t['path']) for t in trajectories};game_sha=sha(a.games);state_sha=sha(a.state)
    result=dict(status='preparing',games_sha256=game_sha,state_sha256=state_sha,trajectory_sha256=input_sha,
        training_games=len(training),samples=sum(t['samples'] for t in trajectories),
        native_source_sha256=sha(Path(__file__).with_name('gather.c')),
        native_library_sha256=sha(Path(__file__).with_name('libgather.so')),
        native_reader_sha256=sha(Path(__file__).with_name('native_reader.py')),
        probe_sha256=sha(Path(__file__)),cases=[],bitwise_checks=0)
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    reader=NumericRollout(max_bytes=128*1024**3)
    try:
        start=time.perf_counter()
        for t in trajectories:
            count=0
            for sample in read_trajectory(t['path']):reader.append(sample);count+=1
            if count!=t['samples']:raise ValueError('Incomplete trajectory')
        reader.finish();result['numeric_pack_seconds']=time.perf_counter()-start
        result['numeric_bytes']=reader.disk_bytes;result['record_count']=reader.count
        if reader.count!=64888:raise ValueError('Unexpected training-decision count')
        rng=np.random.default_rng();rng.bit_generator.state=json.loads(a.state.read_text())['trainer_rng_state']
        critic=rng.permutation(reader.count);rng.permutation(reader.count)
        actor=rng.permutation(reader.count)
        batches=[actor[i*512:(i+1)*512] for i in range(12)]
        batches += [critic[i*512:(i+1)*512] for i in range(8)]
        batches += [np.arange(i*512,(i+1)*512,dtype=np.int64) for i in range(4)]
        batches.append(np.array([0,reader.count-1,0,4,4,17],dtype=np.int64))
        original=reader._gather_coalesced
        native=types.MethodType(NativeNumericRollout._gather_coalesced,reader)
        # First compare every field, including padding and duplicate rows, exactly.
        for n,indices in enumerate(batches):
            reader._gather_coalesced=original;x=reader.gather(indices)
            reader._gather_coalesced=native;y=reader.gather(indices)
            if set(x)!=set(y):raise ValueError('Field keys differ')
            for key in x:
                if x[key].shape!=y[key].shape or x[key].dtype!=y[key].dtype or array_hash(x[key])!=array_hash(y[key]):
                    raise ValueError(f'Input mismatch at batch {n} field {key}')
                result['bitwise_checks']+=1
            del x,y
        # Paired timing, same 24 real batches, alternating order. The small
        # duplicate test above is validation-only and not in speed numbers.
        for label,method,workers in [('baseline4-1',original,4),('baseline1-1',original,1),('native4-1',native,4),
                                      ('native4-2',native,4),('baseline1-2',original,1),('baseline4-2',original,4)]:
            reader._gather_coalesced=method;reader.read_workers=workers;before=reader.stats();times=[];cpu=[]
            for indices in batches[:24]:
                w=time.perf_counter();c=time.process_time();data=reader.gather(indices)
                times.append(time.perf_counter()-w);cpu.append(time.process_time()-c);del data
            case=dict(label=label,workers=workers,batches=len(times),wall_seconds=sum(times),median_batch_ms=1000*statistics.median(times),
                min_batch_ms=1000*min(times),max_batch_ms=1000*max(times),process_cpu_seconds=sum(cpu),
                reader=stats_diff(before,reader.stats()))
            result['cases'].append(case);print(json.dumps(case),flush=True)
        # A one-reader cProfile sample exposes the inner Python-loop cost. The
        # timed A/B above and full update use the original four-reader setting.
        reader._gather_coalesced=original;reader.read_workers=1
        profile=cProfile.Profile();profile.enable()
        for indices in batches[:3]:data=reader.gather(indices);del data
        profile.disable();stream=io.StringIO();pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumtime').print_stats(30)
        (out/'cprofile-one-worker.txt').write_text(stream.getvalue())
        result.update(status='complete',games_unchanged=sha(a.games)==game_sha,state_unchanged=sha(a.state)==state_sha,
            trajectories_unchanged=all(sha(k)==v for k,v in input_sha.items()))
    finally:reader.close()
    if not all(result.get(k) for k in ('games_unchanged','state_unchanged','trajectories_unchanged')):
        raise RuntimeError('Frozen probe inputs changed')
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','samples','numeric_bytes','numeric_pack_seconds','bitwise_checks','cases')}),flush=True)
if __name__=='__main__':main()
