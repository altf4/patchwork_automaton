"""Matched v4 collection benchmark with frozen policies and no training."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace


async def run(args):
    import numpy as np
    from examples.train_native_ppo import collect,pin_opponents
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.hartford_ab import training_schedule
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.hartford.native_ppo_experiment import planned,verify_historical,hashes
    from patchwork_automaton.rl.hartford_evaluation import atomic_json,sha256
    from patchwork_automaton.hartford.native_playback import library_path
    from patchwork_automaton.hartford.historical_identity_runtime import VERSION as HISTORICAL_RUNTIME
    configure_runtime('cpu',hide_gpu=True)
    args.output.mkdir(parents=True,exist_ok=False)
    with device_scope('cpu'):
        model=StandardPolicy.load(args.policy).model
    historical=verify_historical(json.loads(args.historical.read_text()))
    config=dict(workers=args.workers,reserve_gib=100,game_timeout=60,policy_temperature=.5,
                inference_processes=args.inference_processes,
                opponent_inference_processes=args.inference_processes,record_inference_stats=True,
                historical_opponents=historical,historical_runtime_projection=HISTORICAL_RUNTIME,seed=args.seed,warmup_seed=args.seed+100000,
                rounds=1 if args.games==40 else 50,warmup_games=40 if args.games==40 else 2000,
                games_per_round=args.games,smoke=args.games==40)
    schedule=pin_opponents(planned(config,1),args.policy,historical)
    # collect() only checks frozen optimizer/RNG state; no trainer is needed.
    frozen=SimpleNamespace(optimizer=SimpleNamespace(variables=[]),
        critic_optimizer=SimpleNamespace(variables=[]),rng=np.random.default_rng(0))
    original=sha256(args.policy)
    protocol=dict(policy=str(args.policy),policy_sha256=original,
        policy_manifest_sha256=sha256(args.policy.with_suffix('.manifest.json')),
        historical=historical,backend=args.backend,workers=args.workers,
        learner_inference_processes=args.inference_processes,
        opponent_inference_processes=args.inference_processes,
        games=args.games,seed=args.seed,temperature=.5,game_timeout=60,training=False,
        native_library_sha256=sha256(library_path()),feature_fingerprint=StandardPolicy(model).encoder.manifest()['fingerprint'])
    atomic_json(args.output/'protocol.json',protocol)
    def progress(phase,**values):
        atomic_json(args.output/'progress.json',dict(phase=phase,**values))
        print(json.dumps(dict(phase=phase,**values)),flush=True)
    start=time.monotonic()
    rows=await collect(model,frozen,schedule,args.output/'collection',0,config,progress)
    elapsed=time.monotonic()-start
    assert sha256(args.policy)==original
    result=dict(protocol=protocol,seconds=elapsed,games_per_minute=len(rows)*60/elapsed,
        games=rows,natural_terminal_games=sum(not r.get('adjudicated') for r in rows),
        adjudications=dict(Counter(r.get('reason') for r in rows if r.get('adjudicated'))),
        decisions=sum(r['decisions'] for r in rows),success=True)
    atomic_json(args.output/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('games','protocol')}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('policy',type=Path)
    p.add_argument('historical',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--backend',choices=('python','rust','verify'),required=True)
    p.add_argument('--workers',type=int,default=48)
    p.add_argument('--inference-processes',type=int,default=1,
                   help='Inference processes per side (learner and opponent)')
    p.add_argument('--games',type=int,choices=(40,1000),default=1000)
    p.add_argument('--seed',type=int,default=452611160000)
    args=p.parse_args()
    if not 1 <= args.inference_processes <= args.workers:
        p.error('Inference processes must be between one and the worker count')
    os.environ['PATCHWORK_NATIVE_ENCODER']=args.backend
    os.environ.setdefault('PATCHWORK_STANDARD_PLAYBACK','python')
    asyncio.run(run(args))


if __name__=='__main__':main()
