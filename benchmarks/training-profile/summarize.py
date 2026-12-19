"""Validate the two replays and summarize non-overlapping main-thread spans."""
import csv
import gzip
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
CHECKPOINT='12f263e2024014574c96130fc707fee95cdb9837130e498f27d27661fa5ce623'


def load(name):
    directory=ROOT/'results'/name
    d=json.loads((directory/'report.json').read_text());g=json.loads((directory/'guard-status.json').read_text())
    assert d['status']=='complete' and g['status']=='exited' and g['exit_code']==0
    assert d['checkpoint_sha256']['policy.keras']==CHECKPOINT
    assert all(d[k] for k in ('checkpoint_unchanged','games_unchanged','trajectories_unchanged','source_unchanged'))
    assert d['training_games']==800 and d['validation_games_excluded']==200
    assert d['config']['train_batch']==512 and d['config']['ppo_epochs']==2
    assert d['pipeline']['compact_device_cache'] and d['pipeline']['policy_cache_device']=='/GPU:0'
    return d


def gpu_samples(name):
    rows=list(csv.reader((ROOT/'results'/name/'nvidia-smi.csv').open()))
    usage=[int(r[1]) for r in rows if len(r)>3 and r[1].strip().isdigit()]
    memory=[int(r[3]) for r in rows if len(r)>3 and r[3].strip().isdigit()]
    assert usage and memory
    return dict(samples=len(usage),mean_device_utilization_percent=statistics.mean(usage),
        median_device_utilization_percent=statistics.median(usage),
        fraction_samples_at_most_25_percent=sum(x<=25 for x in usage)/len(usage),
        peak_device_memory_mib=max(memory),note='Device-wide 0.5-second samples; not process-specific or GPU computational efficiency.')


def merge(intervals):
    result=[]
    for start,end in sorted(intervals):
        if result and start<=result[-1][1]: result[-1][1]=max(end,result[-1][1])
        else: result.append([start,end])
    return result


def duration(intervals):return sum(y-x for x,y in merge(intervals))/1e9


def intersect(a,b):return [(max(x,u),min(y,v)) for x,y in a for u,v in b if min(y,v)>max(x,u)]


def main():
    a,b=load('control'),load('profile')
    for key in ('initial','checkpoint_sha256','trajectory_sha256','games_sha256','source_files','config','pipeline','script_sha256'):
        assert a[key]==b[key],key
    assert a['training_samples']==b['training_samples'] and a['training_samples']==64888
    assert a['result']['accepted_steps']==b['result']['accepted_steps']
    assert a['result']['critic_steps']==b['result']['critic_steps']
    assert a['result']['rejected_epochs']==b['result']['rejected_epochs']
    assert a['final']['rng']==b['final']['rng']
    guard=[]
    for name in ('control','profile'):
        rows=[]
        for line in (ROOT/'results'/name/'run.log').read_text().splitlines():
            try:x=json.loads(line)
            except ValueError:continue
            v=x.get('update',{})
            if v.get('phase')=='guard_result':rows.append({k:v[k] for k in ('epoch','attempt','accepted','reasons','mean_kl','max_state_kl')})
        guard.append(rows)
    assert [(x['epoch'],x['attempt'],x['accepted'],x['reasons']) for x in guard[0]]==[(x['epoch'],x['attempt'],x['accepted'],x['reasons']) for x in guard[1]]
    es=json.load(gzip.open(ROOT/'results'/'profile'/'host-spans.json.gz','rt'))['events']
    whole=next(x for x in es if x[0]=='full_update')
    labels=('initial_rollout_scan','actor_batch_wait','step_call','step_result_sync','guard_scan')
    spans={name:[(x[3],x[4]) for x in es if x[0]==name and x[1]==whole[1]] for name in labels}
    for i,k in enumerate(labels):
        for other in labels[i+1:]:assert not intersect(spans[k],spans[other]),(k,other)
    seconds={k:duration(v) for k,v in spans.items()}
    union=duration([v for group in spans.values() for v in group]);total=(whole[4]-whole[3])/1e9
    critic=[(x[3],x[4]) for x in es if x[0]=='critic_fit']
    steps=[x for x in es if x[0]=='step_call' and x[1]==whole[1]]
    sync=[x for x in es if x[0]=='step_result_sync' and x[1]==whole[1]]
    assert len(steps)==len(sync)==635 and len(guard[1])==5
    attempts=[]
    for i,proposal in enumerate(guard[1]):
        events=steps[i*127:(i+1)*127]+sync[i*127:(i+1)*127]
        attempts.append(dict(**proposal,actor_step_calls=len(events)//2,actor_step_seconds=sum(v[4]-v[3] for v in events)/1e9))
    traces=json.loads((ROOT/'results'/'profile'/'gpu-trace-summary.json').read_text())
    memory=[]
    for name in ('control','profile'):
        samples=[json.loads(s) for s in (ROOT/'results'/name/'host-memory-samples.jsonl').read_text().splitlines()]
        memory.append(min(x['available_bytes'] for x in samples)/1024**3)
    metrics=('loss','policy_loss','value_loss','entropy','approx_kl','exact_kl','max_state_kl','gradient_norm','critic_gradient_norm')
    result=dict(status='complete',training_games=a['training_games'],training_samples=a['training_samples'],
        baseline_seconds=a['update_seconds'],profile_seconds=b['update_seconds'],
        observed_profile_overhead_percent=100*(b['update_seconds']/a['update_seconds']-1),
        initial_state_equal=True,identical_guard_decisions=True,final_hash_equal={k:a['final'][k]==b['final'][k] for k in ('model','actor_optimizer','critic_optimizer')},
        final_metrics={k:dict(baseline=a['result'].get(k),profile=b['result'].get(k)) for k in metrics},
        accepted_actor_steps=a['result']['accepted_steps'],attempted_actor_steps=len(steps),critic_steps=a['result']['critic_steps'],
        rejected_actor_proposals=a['result']['rejected_epochs'],profile_main_thread_seconds=seconds,
        profile_main_thread_other_seconds=total-union,profile_main_thread_total_seconds=total,
        critic_fit_wall_seconds=duration(critic),actor_wait_overlapping_critic_seconds=duration(intersect(spans['actor_batch_wait'],critic)),
        actor_attempts=attempts,control_pipeline=a['result']['pipeline'],profile_pipeline=b['result']['pipeline'],
        gpu_samples={name:gpu_samples(name) for name in ('control','profile')},
        gpu_trace={k:traces[k] for k in ('events','counts','observed_event_span_seconds','activity_union_seconds','kernel_union_seconds','sum_kernel_seconds','kernel_name_categories','errors')},
        min_available_gib=dict(control=memory[0],profile=memory[1]))
    (ROOT/'results'/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
