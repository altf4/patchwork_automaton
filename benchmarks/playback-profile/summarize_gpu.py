"""Summarize matched CPU/GPU self-play timing and sampled GPU utilization."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics


def summarize(manifest, root):
    if manifest['status']!='complete': raise ValueError('Benchmark has not completed')
    phases=manifest['phases']; pairs=[]; outcomes=Counter(); aggregate={}
    for p in phases:
        outcomes.update({p['configuration']+':'+k:v for k,v in p['outcomes'].items()})
    for pair in range(1,manifest['pairs']+1):
        rows={r['configuration']:r for r in phases if r['pair']==pair}
        if set(rows)!={'cpu','gpu'} or len([r for r in phases if r['pair']==pair])!=2:
            raise ValueError('Incomplete or duplicate paired phase')
        a,b=rows['cpu'],rows['gpu']
        pairs.append(dict(pair=pair,cpu_seconds=a['wall_seconds'],gpu_seconds=b['wall_seconds'],
            cpu_games_per_minute=a['games_per_minute'],gpu_games_per_minute=b['games_per_minute'],
            gpu_vs_cpu_throughput_ratio=b['games_per_minute']/a['games_per_minute']))
    for kind in ('cpu','gpu'):
        rows=[r for r in phases if r['configuration']==kind]
        requests=sum(r[role+'_requests'] for r in rows for role in ('learner','opponent'))
        calls=sum(r[role+'_calls'] for r in rows for role in ('learner','opponent'))
        cpu=sum(r[role+'_replica_cpu_seconds'] for r in rows for role in ('learner','opponent'))
        queue=sum(r[role+'_requests']*r[role+'_mean_queue_ms'] for r in rows for role in ('learner','opponent'))/requests
        seconds=sum(r['wall_seconds'] for r in rows);games=sum(r['games'] for r in rows)
        samples=[]
        for row in rows:
            path=root/f"pair-{row['pair']:02d}"/kind/'gpu.csv'
            for sample in csv.reader(path.open()):
                try: samples.append([float(sample[i].strip()) for i in (1,2,3)])
                except (ValueError,IndexError): continue
        aggregate[kind]=dict(games=games,seconds=seconds,games_per_minute=60*games/seconds,
            requests=requests,calls=calls,mean_batch=requests/calls,mean_queue_ms=queue,
            inference_replica_cpu_seconds=cpu,inference_replica_cpu_ms_per_request=1000*cpu/requests,
            gpu_samples=len(samples),sampled_mean_gpu_util_percent=statistics.mean(x[0] for x in samples) if samples else None,
            sampled_max_gpu_memory_mib=max(x[1] for x in samples) if samples else None,
            sampled_mean_gpu_power_w=statistics.mean(x[2] for x in samples) if samples else None)
    return dict(configurations=aggregate,pairs=pairs,matched_games=manifest['comparisons'],outcomes=dict(outcomes),
        gpu_to_cpu_throughput_ratio=aggregate['gpu']['games_per_minute']/aggregate['cpu']['games_per_minute'],
        checkpoint_sha256=manifest['checkpoint_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args(); result=summarize(json.loads((args.root/'manifest.json').read_text()),args.root)
    text=json.dumps(result,indent=2)+'\n'
    if args.output: args.output.write_text(text)
    else: print(text,end='')
if __name__=='__main__':main()
