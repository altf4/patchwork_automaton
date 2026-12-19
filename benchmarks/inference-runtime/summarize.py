"""Validate and summarize saved matched TensorFlow CPU playback results."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CHECKPOINT='12f263e2024014574c96130fc707fee95cdb9837130e498f27d27661fa5ce623'


def load(name):
    d=ROOT/'results'/name
    m=json.loads((d/'manifest.json').read_text());g=json.loads((d/'guard-status.json').read_text())
    assert m['status']=='complete' and g['status']=='exited' and g['exit_code']==0
    assert m['checkpoint_sha256']==CHECKPOINT
    digests=set(); sources=set(); libs=set()
    for p in m['phases']:
        assert p['status']=='complete' and p['onednn']==('1' if p['phase']=='onednn' else '0')
        assert p['onednn_runtime']==(p['phase']=='onednn')
        assert (p['workers'],p['runners'],p['learner_replicas'],p['opponent_replicas'],p['cpu_intra_threads'])==(48,2,2,2,1)
        assert not p['learning_updates']
        digests.add(p['weights_sha256']);sources.add(json.dumps(p['source_sha256'],sort_keys=True));libs.add(p['native_library_sha256'])
        for snap in ('replica_before','replica_after'):
            for item in p[snap]:
                for role in ('learner','opponent'):
                    for r in item[role]['replicas']:
                        assert r['version']==250 and r['intra_op_threads']==1 and not r['visible_gpus']
                        assert 'value' in r['output_placements'] and r['weights_sha256']==p['weights_sha256']
    assert len(digests)==len(sources)==len(libs)==1
    return m


def main():
    pilot,full=(load(name) for name in ('preflight','full'))
    for key in ('checkpoint_sha256','phase_sha256','parity_sha256','driver_sha256'):
        assert pilot[key]==full[key]
    assert full['phase_order']==['baseline-onednn','onednn-baseline']
    assert len(full['comparisons'])==2
    arms={}
    for name in ('baseline','onednn'):
        phases=[p for p in full['phases'] if p['phase']==name]
        assert len(phases)==2
        v=dict(games=sum(p['games'] for p in phases),wall_seconds=sum(p['wall_seconds'] for p in phases))
        v['games_per_minute']=60*v['games']/v['wall_seconds']
        for role in ('learner','opponent'):
            for key in ('replica_cpu_seconds','inference_seconds','requests','calls'):
                v[role+'_'+key]=sum(p[role+'_'+key] for p in phases)
            v[role+'_mean_batch']=v[role+'_requests']/v[role+'_calls']
        v['individual_phases']=[dict(pair=p['pair'],wall_seconds=p['wall_seconds'],games_per_minute=p['games_per_minute']) for p in phases]
        arms[name]=v
    a,b=arms['baseline'],arms['onednn'];assert a['games']==b['games']
    t=[c['trajectory'] for c in full['comparisons']]
    mem=[json.loads(s) for s in (ROOT/'results'/'full'/'host-memory-samples.jsonl').read_text().splitlines()]
    out=dict(arms=arms,throughput_change_percent=100*(b['games_per_minute']/a['games_per_minute']-1),
        elapsed_change_percent=100*(b['wall_seconds']/a['wall_seconds']-1),
        games_compared=sum(c['games'] for c in full['comparisons']),
        games_matching=sum(c['matching'] for c in full['comparisons']),
        differing_game_indices=[dict(pair=c['pair'],indices=c['differing_indices']) for c in full['comparisons'] if c['differing_indices']],
        learner_trajectory_games=sum(x['compared_games'] for x in t),learner_records=sum(x['records'] for x in t),
        feature_action_mismatches=sum(x['feature_mismatch_count'] for x in t),
        learner_memory_outside_tolerance=sum(x['memory_mismatch_count'] for x in t),
        learner_values_or_logp_outside_tolerance=sum(x['output_mismatch_count'] for x in t),
        max_abs_memory_error=max(x['max_abs_memory_error'] for x in t),
        max_abs_value_error=max(x['max_abs_value_error'] for x in t),
        max_abs_logp_error=max(x['max_abs_logp_error'] for x in t),
        skipped_adjudicated=sum(len(x['skipped_adjudicated']) for x in t),
        min_available_gib=min(x['available_bytes'] for x in mem)/1024**3)
    (ROOT/'results'/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':main()
