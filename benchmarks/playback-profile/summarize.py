"""Summarize disjoint CPU buckets and separately identify replica service spans."""
import argparse
import json
from pathlib import Path


def summarize(data):
    stages = data['stages']
    def stage(*names):
        return sum(stages.get(name, {}).get('exclusive_cpu', 0.) for name in names)
    grouped = {
        'inference replicas (network, batching and IPC)': data['learner_replica_cpu_seconds'] + data['opponent_replica_cpu_seconds'],
        'feature and action encoding': stage('feature_encoding', 'action_encoding'),
        'observation objects': stage('observation_objects'),
        'RustMage native calls including protocol': stage('native_initialization', 'native_request_observe', 'native_request_step', 'native_request_act', 'native_close'),
        'binding JSON and copies': stage('binding_other', 'request_json', 'response_copy', 'response_json'),
        'history tracking': stage('history_observe', 'history_arrays'),
        'policy bookkeeping and sampling': stage('policy_other'),
        'rollout writing': stage('rollout_write', 'rollout_close'),
        'game-side inference pipe CPU': stage('inference_pipe'),
        'other game work and instrumentation': stage('game_other', 'match_initialization'),
        'worker supervision and coordinator': data['parent_worker_cpu_seconds'] + data.get('coordinator_cpu_seconds', 0.),
    }
    child_attributed = sum(v['exclusive_cpu'] for v in stages.values())
    grouped['unattributed game-child CPU'] = data['child_cpu_seconds'] - child_attributed
    total = data['child_cpu_seconds'] + data['parent_worker_cpu_seconds'] + data.get('coordinator_cpu_seconds', 0.) + data['learner_replica_cpu_seconds'] + data['opponent_replica_cpu_seconds']
    if abs(sum(grouped.values())-total)>max(.01, total*1e-6):
        raise ValueError('Unrecognized stage or CPU attribution mismatch')
    return {'games':data['games'], 'wall_seconds':data['wall_seconds'],
            'games_per_minute':data['games_per_minute'], 'decisions':data['decisions'],
            'cpu_seconds':total, 'mean_cores':total/data['wall_seconds'],
            'cpu_breakdown':[{ 'category':name, 'cpu_seconds':value, 'percent':100*value/total}
                             for name,value in sorted(grouped.items(), key=lambda kv:-kv[1])],
            'service_stage_overlapping_wall_seconds':data.get('service_stage_wall_seconds', {}),
            'outcomes':data['outcomes'], 'draw_reasons':data['draw_reasons']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    text=json.dumps(summarize(json.loads(args.summary.read_text())),indent=2)+'\n'
    if args.output: args.output.write_text(text)
    else: print(text,end='')

if __name__ == '__main__': main()
