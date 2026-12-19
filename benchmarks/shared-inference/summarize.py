"""Validate and summarize the saved shared-input benchmark manifests."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINT = '12f263e2024014574c96130fc707fee95cdb9837130e498f27d27661fa5ce623'


def load(name):
    path = ROOT / 'results' / name
    manifest = json.loads((path / 'manifest.json').read_text())
    guard = json.loads((path / 'guard-status.json').read_text())
    assert manifest['status'] == 'complete' and guard['status'] == 'exited' and guard['exit_code'] == 0
    assert manifest['checkpoint_sha256'] == CHECKPOINT
    assert (manifest['workers'], manifest['runners'], manifest['learner_replicas'],
            manifest['opponent_replicas'], manifest['cpu_intra_threads']) == (48, 2, 2, 2, 1)
    digests = set()
    for phase in manifest['phases']:
        for when in ('replica_before', 'replica_after'):
            for item in phase[when]:
                for role in ('learner', 'opponent'):
                    for replica in item[role]['replicas']:
                        assert replica['version'] == 250 and replica['intra_op_threads'] == 1
                        assert not replica['visible_gpus'] and 'value' in replica['output_placements']
                        shared = phase['configuration'] == 'shared'
                        assert bool(replica.get('shared_transport', False)) == shared
                        if shared:
                            assert replica['shared_verify'] == manifest['verify_inputs']
                        digests.add(replica['weights_sha256'])
    assert len(digests) == 1
    assert len(manifest['comparisons']) == manifest['pairs']
    return manifest


def main():
    verify, pilot, full = (load(name) for name in ('verify', 'preflight', 'full'))
    assert verify['verify_inputs'] and not pilot['verify_inputs'] and not full['verify_inputs']
    for key in ('transport_sha256', 'driver_sha256', 'source_sha256', 'native_library_sha256'):
        assert verify[key] == pilot[key] == full[key]
    assert full['phase_order'] == ['baseline-shared', 'shared-baseline']
    vphase = next(p for p in verify['phases'] if p['configuration'] == 'shared')
    verification = {}
    for role in ('learner', 'opponent'):
        v = vphase[role+'_transport']
        assert v['shared_requests'] > 0 and v['shared_requests'] == v['verified_requests']
        verification[role] = v
    arms = {}
    for name in ('baseline', 'shared'):
        phases = [p for p in full['phases'] if p['configuration'] == name]
        assert len(phases) == full['pairs']
        result = {'games': sum(p['games'] for p in phases),
                  'wall_seconds': sum(p['wall_seconds'] for p in phases),
                  'worker_cpu_seconds': sum(p['parent_worker_cpu_seconds'] for p in phases),
                  'coordinator_cpu_seconds': sum(p['coordinator_cpu_seconds'] for p in phases)}
        result['games_per_minute'] = 60 * result['games'] / result['wall_seconds']
        for role in ('learner', 'opponent'):
            for key in ('replica_cpu_seconds', 'inference_seconds', 'requests', 'calls'):
                result[role + '_' + key] = sum(p[role + '_' + key] for p in phases)
            result[role + '_mean_batch'] = result[role + '_requests'] / result[role + '_calls']
            if name == 'shared':
                result[role + '_transport'] = {key: sum(p[role+'_transport'][key] for p in phases)
                    for key in ('shared_requests', 'fallback_requests', 'shared_bytes', 'verified_requests')}
                result[role + '_transport']['max_payload_bytes'] = max(p[role+'_transport']['max_payload_bytes'] for p in phases)
                assert result[role + '_transport']['shared_requests'] + result[role + '_transport']['fallback_requests'] == result[role + '_requests']
        result['individual_phases'] = [{'pair': p['pair'], 'wall_seconds': p['wall_seconds'],
                                        'games_per_minute': p['games_per_minute']} for p in phases]
        arms[name] = result
    a, b = arms['baseline'], arms['shared']
    assert a['games'] == b['games']
    comparisons = full['comparisons']
    t = [c['trajectory'] for c in comparisons]
    samples = [json.loads(line) for line in (ROOT/'results'/'full'/'host-memory-samples.jsonl').read_text().splitlines()]
    summary = dict(checkpoint_sha256=full['checkpoint_sha256'], cpu_model=full['cpu_model'],
        logical_cpus=full['logical_cpus'], phase_order=full['phase_order'], arms=arms,
        min_available_gib=min(x['available_bytes'] for x in samples)/1024**3,
        throughput_change_percent=100*(b['games_per_minute']/a['games_per_minute']-1),
        elapsed_reduction_percent=100*(1-b['wall_seconds']/a['wall_seconds']),
        games_compared=sum(c['games'] for c in comparisons), games_matching=sum(c['matching'] for c in comparisons),
        differing_game_indices=[dict(pair=c['pair'], indices=c['differing_indices']) for c in comparisons if c['differing_indices']],
        learner_trajectory_games=sum(x['compared_games'] for x in t), learner_records=sum(x['records'] for x in t),
        feature_action_mismatches=sum(x['feature_mismatch_count'] for x in t),
        learner_memory_outside_tolerance=sum(x['memory_mismatch_count'] for x in t),
        learner_values_or_logp_outside_tolerance=sum(x['output_mismatch_count'] for x in t),
        max_abs_memory_error=max(x['max_abs_memory_error'] for x in t),
        max_abs_value_error=max(x['max_abs_value_error'] for x in t),
        max_abs_logp_error=max(x['max_abs_logp_error'] for x in t),
        skipped_adjudicated=sum(len(x['skipped_adjudicated']) for x in t), verification=verification)
    out = ROOT / 'results' / 'summary.json'
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
