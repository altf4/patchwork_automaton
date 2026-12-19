"""Summarize paired games/second and inference CPU from a completed A/B run."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(m):
    if m['status'] != 'complete': raise ValueError('Comparison has not completed')
    phases = m['phases']
    pairs = []
    outcomes = Counter()
    for row in phases: outcomes.update({row['configuration']+':'+k:v for k,v in row['outcomes'].items()})
    for pair_id in range(1,m['pairs']+1):
        rows={r['configuration']:r for r in phases if r['pair']==pair_id}
        if set(rows)!={'four_plus_two','two_plus_two'}: raise ValueError('Missing or duplicate configuration')
        a,b=rows['four_plus_two'],rows['two_plus_two']
        if a['games']!=b['games']: raise ValueError('Different sample sizes')
        pairs.append(dict(pair=pair_id, baseline_seconds=a['wall_seconds'], candidate_seconds=b['wall_seconds'],
            baseline_games_per_minute=a['games_per_minute'], candidate_games_per_minute=b['games_per_minute'],
            speedup_percent=100*(a['wall_seconds']/b['wall_seconds']-1)))
    sums = {}
    for label in ('four_plus_two','two_plus_two'):
        rows=[r for r in phases if r['configuration']==label]
        seconds=sum(r['wall_seconds'] for r in rows); games=sum(r['games'] for r in rows)
        role={}
        for name in ('learner','opponent'):
            requests=sum(r[name+'_requests'] for r in rows)
            calls=sum(r[name+'_calls'] for r in rows)
            cpu=sum(r[name+'_replica_cpu_seconds'] for r in rows)
            role[name]=dict(requests=requests,calls=calls,mean_batch=requests/calls,
                cpu_seconds=cpu,cpu_ms_per_request=1000*cpu/requests,
                mean_queue_ms=sum(r[name+'_mean_queue_ms']*r[name+'_requests'] for r in rows)/requests)
        sums[label]=dict(games=games,wall_seconds=seconds,games_per_minute=60*games/seconds,roles=role)
    speedup=(sums['two_plus_two']['games_per_minute']/sums['four_plus_two']['games_per_minute']-1)*100
    return dict(configurations=sums,pairs=pairs,aggregate_speedup_percent=speedup,
                matched_games=m['comparisons'],outcomes=dict(outcomes),checkpoint_sha256=m['checkpoint_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args(); text=json.dumps(summarize(json.loads(args.manifest.read_text())),indent=2)+'\n'
    if args.output: args.output.write_text(text)
    else: print(text,end='')
if __name__=='__main__':main()
