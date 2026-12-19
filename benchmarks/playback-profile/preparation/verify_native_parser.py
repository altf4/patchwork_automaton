"""Lockstep Standard parser-only candidate against the Python reference.

This does not use the incompatible native mono-red numerical encoder. Every
private native view is compared with the corresponding Python-redacted view;
Standard choices, numerical arrays and Python histories are compared exactly.
"""
import argparse
import cProfile
from collections import Counter
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import time

import numpy as np
from patchwork_automaton.backends.rustmage import RustMageMatch, domain_action
from patchwork_automaton.baselines.standard import StandardAggro
from patchwork_automaton.baselines.standard_decks import STANDARD_DECKS, standard_deck
from patchwork_automaton.neural.history import History
from patchwork_automaton.neural.native_pipeline import NativeObservation
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.neural.standard_features import StandardEncoder


def check_arrays(a,b):
    if set(a)!=set(b): raise AssertionError(f'Array keys differ: {set(a)^set(b)}')
    for k in a:
        if a[k].dtype!=b[k].dtype or a[k].shape!=b[k].shape or not np.array_equal(a[k],b[k]):
            raise AssertionError(f'Array {k} differs: {a[k].shape} {b[k].shape}')


def run(args):
    result=dict(status='running', games=[], views=0, decisions=0, encoded_decisions=0,
                action_kinds={}, decision_kinds={}, interpretation='Parser-only with Python Standard encoder and history; not the native mono-red numerical encoder.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    save(); actions=Counter(); kinds=Counter(); encoder=StandardEncoder();start=time.perf_counter()
    profiler=cProfile.Profile() if args.cprofile else None
    try:
        for pair_no,pair in enumerate(combinations_with_replacement(STANDARD_DECKS,2)):
            for repeat in range(args.games_per_pair):
                seed=args.seed+pair_no*args.games_per_pair+repeat;start_player=f'P{repeat%2}'
                os.environ['PATCHWORK_OBSERVATION_PIPELINE']='python'
                reference=RustMageMatch(*(standard_deck(d) for d in pair),seed=seed,starting_player=start_player)
                os.environ['PATCHWORK_OBSERVATION_PIPELINE']='rust'
                candidate=RustMageMatch(*(standard_deck(d) for d in pair),seed=seed,starting_player=start_player)
                histories=[[History(encoder.registry) for _ in range(2)] for _ in range(2)]
                policies=[StandardAggro(deck) for deck in pair]
                try:
                    for decision_no in range(args.max_decisions):
                        views=[]
                        for player in range(2):
                            viewer=f'P{player}'
                            a=learning_observation(reference,viewer); b=learning_observation(candidate,viewer)
                            if not isinstance(b.native,NativeObservation): raise AssertionError('Native parser was not used')
                            if a.native!=b.native.full(): raise AssertionError(f'Private observation differs for {viewer}')
                            if (a.turn,a.terminal,a.outcome,a.decision.kind if a.decision else None)!=(b.turn,b.terminal,b.outcome,b.decision.kind if b.decision else None):
                                raise AssertionError(f'Observation metadata differs for {viewer}')
                            histories[0][player].observe(a); histories[1][player].observe(b)
                            views.append((a,b));result['views']+=1
                        if views[0][0].terminal:
                            result['games'].append(dict(seed=seed,decks=pair,decisions=decision_no,status='terminal',turn=views[0][0].turn));break
                        if views[0][0].turn>50:
                            result['games'].append(dict(seed=seed,decks=pair,decisions=decision_no,status='turn_limit',turn=views[0][0].turn));break
                        active=[i for i,(a,b) in enumerate(views) if a.decision is not None]
                        if len(active)!=1 or views[active[0]][1].decision is None: raise AssertionError('Decision actor differs')
                        player=active[0];a,b=views[player]
                        ca,cb=encoder.expand_options(a.decision),encoder.expand_options(b.decision)
                        if ca!=cb: raise AssertionError('Standard legal choices differ')
                        # Disable mono-red native encoding: materialize its Standard private
                        # view and use the same Standard encoder as the reference.
                        b_python=b._replace(native=b.native.full())
                        if profiler: profiler.enable()
                        try: ea=encoder.encode(a,choices=ca)
                        finally:
                            if profiler: profiler.disable()
                        eb=encoder.encode(b_python,choices=cb)
                        if ea.responses!=eb.responses or ea.actions!=eb.actions:raise AssertionError('Encoded action mapping differs')
                        check_arrays(ea.arrays,eb.arrays)
                        if len(ca)>1:check_arrays(histories[0][player].take(a),histories[1][player].take(b))
                        result['encoded_decisions']+=1;result['decisions']+=1;kinds[a.decision.kind]+=1
                        response=policies[player].choose(a)
                        for match,obs in ((reference,a),(candidate,b)):
                            option=next(o for o in obs.decision.options if o.id==response.option)
                            action=option.constraints['action'] if option.kind=='finite' else domain_action(option,response.value)
                            raw=match._raw(obs.actor.value)
                            updated=match.native_game.step(raw,int(option.id.split(':')[1])) if option.kind=='finite' else match.native_game.act(raw,action)
                            match._after_action(updated,obs.actor.value,raw['revision'])
                        actions[action['kind']]+=1
                    else: raise AssertionError(f'Decision cap reached in seed {seed}')
                finally:
                    reference.close();candidate.close()
                result.update(action_kinds=dict(actions),decision_kinds=dict(kinds),seconds=time.perf_counter()-start);save()
                print(json.dumps(dict(seed=seed,decisions=decision_no,completed=len(result['games']))),flush=True)
        if profiler: profiler.dump_stats(args.cprofile)
        result.update(status='complete',seconds=time.perf_counter()-start);save()
    except BaseException as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}',seconds=time.perf_counter()-start,
                      action_kinds=dict(actions),decision_kinds=dict(kinds));save();raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--games-per-pair',type=int,default=2);p.add_argument('--max-decisions',type=int,default=6000)
    p.add_argument('--seed',type=int,default=1122610310000);p.add_argument('--cprofile',type=Path)
    a=p.parse_args();run(a)
if __name__=='__main__':main()
