"""Validate and summarize the saved actor-only benchmark manifests."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_CHECKPOINT = '12f263e2024014574c96130fc707fee95cdb9837130e498f27d27661fa5ce623'


def load(name):
    path = ROOT / 'results' / name
    manifest = json.loads((path / 'manifest.json').read_text())
    guard = json.loads((path / 'guard-status.json').read_text())
    assert manifest['status'] == 'complete' and guard['status'] == 'exited' and guard['exit_code'] == 0
    assert manifest['checkpoint_sha256'] == EXPECTED_CHECKPOINT
    assert (manifest['workers'], manifest['runners'], manifest['learner_replicas'],
            manifest['opponent_replicas'], manifest['cpu_intra_threads']) == (48, 2, 2, 2, 1)
    digests = set()
    for phase in manifest['phases']:
        for when in ('replica_before', 'replica_after'):
            for item in phase[when]:
                for role in ('learner', 'opponent'):
                    for replica in item[role]['replicas']:
                        assert replica['version'] == 250 and replica['intra_op_threads'] == 1
                        assert not replica['visible_gpus']
                        is_actor_only = phase['configuration'] == 'actor_only' and role == 'opponent'
                        assert bool(replica.get('actor_only', False)) == is_actor_only
                        assert ('value' in replica['output_placements']) != is_actor_only
                        digests.add(replica['weights_sha256'])
    assert len(digests) == 1
    assert len(manifest['comparisons']) == manifest['pairs']
    return manifest


def main():
    shadow, pilot, full = (load(name) for name in ('shadow', 'preflight', 'full'))
    graph = json.loads((ROOT / 'results' / 'actor-graph.json').read_text())
    assert graph['status'] == 'complete' and graph['checkpoint_sha256'] == EXPECTED_CHECKPOINT
    assert graph['actor_graph_actor_captures'] and not graph['actor_graph_critic_captures']
    assert graph['full_graph_actor_captures'] and graph['full_graph_critic_captures']
    assert graph['synthetic_logits_exact'] and graph['synthetic_actor_memory_exact']
    assert shadow['shadow'] and not pilot['shadow'] and not full['shadow']
    for key in ('actor_replica_sha256', 'driver_sha256', 'source_sha256', 'native_library_sha256'):
        assert shadow[key] == pilot[key] == full[key]
    assert full['phase_order'] == ['baseline-actor_only', 'actor_only-baseline']
    check = next(p['shadow'] for p in shadow['phases'] if p['configuration'] == 'actor_only')
    assert check['requests'] and not any(check[k] for k in ('logits_mismatches', 'actor_memory_mismatches', 'critic_passthrough_mismatches'))
    arms = {}
    for name in ('baseline', 'actor_only'):
        phases = [p for p in full['phases'] if p['configuration'] == name]
        assert len(phases) == full['pairs']
        result = {'games': sum(p['games'] for p in phases),
                  'wall_seconds': sum(p['wall_seconds'] for p in phases)}
        result['games_per_minute'] = 60 * result['games'] / result['wall_seconds']
        for role in ('learner', 'opponent'):
            for key in ('replica_cpu_seconds', 'inference_seconds', 'requests', 'calls'):
                result[role + '_' + key] = sum(p[role + '_' + key] for p in phases)
            result[role + '_mean_batch'] = result[role + '_requests'] / result[role + '_calls']
        result['individual_phases'] = [{'pair': p['pair'], 'wall_seconds': p['wall_seconds'],
                                        'games_per_minute': p['games_per_minute']} for p in phases]
        arms[name] = result
    a, b = arms['baseline'], arms['actor_only']
    assert a['games'] == b['games']
    comparisons = full['comparisons']
    t = [c['trajectory'] for c in comparisons]
    summary = dict(checkpoint_sha256=full['checkpoint_sha256'], cpu_model=full['cpu_model'],
        logical_cpus=full['logical_cpus'], phase_order=full['phase_order'], arms=arms,
        throughput_change_percent=100*(b['games_per_minute']/a['games_per_minute']-1),
        elapsed_reduction_percent=100*(1-b['wall_seconds']/a['wall_seconds']),
        opponent_replica_cpu_change_percent=100*(b['opponent_replica_cpu_seconds']/a['opponent_replica_cpu_seconds']-1),
        games_compared=sum(c['games'] for c in comparisons), games_matching=sum(c['matching'] for c in comparisons),
        differing_game_indices=[dict(pair=c['pair'], indices=c['differing_indices']) for c in comparisons if c['differing_indices']],
        learner_trajectory_games=sum(x['compared_games'] for x in t), learner_records=sum(x['records'] for x in t),
        feature_action_mismatches=sum(x['feature_mismatch_count'] for x in t),
        learner_memory_outside_tolerance=sum(x['memory_mismatch_count'] for x in t),
        learner_values_or_logp_outside_tolerance=sum(x['output_mismatch_count'] for x in t),
        max_abs_memory_error=max(x['max_abs_memory_error'] for x in t),
        max_abs_value_error=max(x['max_abs_value_error'] for x in t),
        max_abs_logp_error=max(x['max_abs_logp_error'] for x in t),
        skipped_adjudicated=sum(len(x['skipped_adjudicated']) for x in t), shadow=check, graph=graph)
    out = ROOT / 'results' / 'summary.json'
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
