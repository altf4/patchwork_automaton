"""Frozen 100k agent on the historical three-deck scripted benchmark."""
import asyncio,json,hashlib,random,time
from pathlib import Path
from itertools import product
from collections import Counter
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def cluster_intervals(rows):
 """Historical seeds recur across deck cells; bootstrap the 400 seed clusters."""
 import numpy as np
 groups={}
 for row in rows:groups.setdefault(row['seed'],[]).append(row)
 keys=sorted(groups);sizes={len(v) for v in groups.values()};assert len(keys)==400 and len(sizes)==1
 win=np.array([sum(r['learner_won'] for r in groups[k])/len(groups[k]) for k in keys])
 score=np.array([sum(r['learner_won']+.5*r['draw'] for r in groups[k])/len(groups[k]) for k in keys])
 rng=np.random.default_rng(2026110203);wins=[];scores=[]
 for _ in range(10):
  chosen=rng.integers(0,len(keys),size=(1000,len(keys)));wins.extend(win[chosen].mean(axis=1));scores.extend(score[chosen].mean(axis=1))
 return dict(win_rate_ci95=np.quantile(wins,[.025,.975]).tolist(),score_ci95=np.quantile(scores,[.025,.975]).tolist(),win_rate_ci95_method='10000 bootstrap resamples of 400 seed-offset clusters',score_ci95_method='10000 bootstrap resamples of 400 seed-offset clusters',seed_clusters=400)

async def main():
 loop=asyncio.get_running_loop()
 def tick():
  if not loop.is_closed():loop.call_later(.002,tick)
 loop.call_later(.002,tick)
 from patchwork_automaton.baselines.standard_decks import STANDARD_DECKS
 from patchwork_automaton.neural.devices import configure_runtime,device_scope
 from patchwork_automaton.neural.standard_policy import StandardPolicy
 from patchwork_automaton.neural.inference_processes import weights_digest
 from patchwork_automaton.rl.rustmage_processes import ProcessGameCollector
 from patchwork_automaton.rl.hartford_evaluation import atomic_json,validate_row,outcome_summary
 configure_runtime('cpu',hide_gpu=True)
 prov=json.loads((ROOT/'provenance.json').read_text())
 for name,digest in prov['files'].items():assert sha(ROOT/name)==digest,name
 assert not (ROOT/'results').exists(),'Refuse duplicate evaluation/replay'
 (ROOT/'results/games').mkdir(parents=True)
 checkpoint=ROOT/'checkpoint/policy.keras'
 with device_scope('cpu'):model=StandardPolicy.load(checkpoint).model
 original=weights_digest(model.get_weights());decks=tuple(STANDARD_DECKS);assert len(decks)==3
 seed=802610300000;planned=[]
 for cell,(deck,other) in enumerate(product(decks,repeat=2)):
  for repeat in range(400):
   seat=repeat%2;seating=[other,other];seating[seat]=deck
   planned.append(dict(index=cell*400+repeat,seed=seed+repeat,pairing=sorted((deck,other),key=decks.index),decks=seating,learner_seat=seat,learner_deck=deck,opponent_deck=other,starting_player=f'P{(repeat//2)%2}',partition='evaluation',deck_catalog='standard',behavior_version=100,opponent_kind='scripted'))
 assert len(planned)==len({g['index'] for g in planned})==3600
 strata=Counter((g['learner_deck'],g['opponent_deck'],g['learner_seat'],g['starting_player']) for g in planned);assert len(strata)==36 and set(strata.values())=={100}
 random.Random('historical-standard-baselines:100k:802610300000').shuffle(planned)
 atomic_json(ROOT/'results/schedule.json',planned)
 atomic_json(ROOT/'results/manifest.json',dict(checkpoint_round=100,checkpoint_sha256=sha(checkpoint),policy='sampled temperature 1',opponent_policy='StandardAggro',deck_catalog='original standard-baselines.json',decks=list(decks),games=3600,games_per_matchup=400,seed=seed,seed_reuse='Historical 400 seed offsets shared across all nine cells; confidence intervals cluster by seed',workers=48,inference_processes=2,game_timeout=60,max_turns=50,max_decisions=6000,training=False,source=prov,schedule_sha256=sha(ROOT/'results/schedule.json')))
 rows={};expected={g['index']:g for g in planned};started=time.monotonic()
 def persist(row):
  i=row['index'];assert i not in rows;row=dict(row,actions=None)
  try:validate_row(row,expected[i],checkpoint_round=100)
  except BaseException:
   atomic_json(ROOT/f'results/failures/game-{i}.json',row);raise
  atomic_json(ROOT/f'results/games/game-{i}.json',row);rows[i]=row
  if len(rows)%100==0:
   event=dict(completed=len(rows),total=3600,elapsed_seconds=time.monotonic()-started);atomic_json(ROOT/'results/progress.json',event);print(json.dumps(event),flush=True)
 collector=ProcessGameCollector(model,workers=48,inference_processes=2,inference_device='cpu')
 try:
  await collector.start(version=100);assert collector.policy_digest==original
  await collector.run_schedule([dict(index=g['index'],seed=g['seed'],game=g) for g in planned],progress=persist,game_runner='standard_ppo',version=100,output=None,greedy=False,diagnostics=ROOT/'results/diagnostics',game_timeout=60,max_turns=50,max_decisions=6000)
  stats=collector.stats()
 finally:await collector.close()
 assert set(rows)==set(expected);assert weights_digest(model.get_weights())==original
 for name,digest in prov['files'].items():assert sha(ROOT/name)==digest,name
 allrows=list(rows.values());aggregate=outcome_summary(allrows);aggregate.update(cluster_intervals(allrows))
 by_opponent={deck:outcome_summary([r for r in allrows if r['opponent_deck']==deck]) for deck in decks}
 by_learner={deck:outcome_summary([r for r in allrows if r['learner_deck']==deck]) for deck in decks}
 for deck in decks:
  by_opponent[deck].update(cluster_intervals([r for r in allrows if r['opponent_deck']==deck]));by_learner[deck].update(cluster_intervals([r for r in allrows if r['learner_deck']==deck]))
 matrix={deck:{other:outcome_summary([r for r in allrows if r['learner_deck']==deck and r['opponent_deck']==other]) for other in decks} for deck in decks}
 result=dict(status='complete',checkpoint_round=100,completed_at=datetime.now(timezone.utc).isoformat(),training=False,seconds=time.monotonic()-started,aggregate=aggregate,by_opponent=by_opponent,by_learner=by_learner,matchups=matrix,stats=stats,source_and_checkpoint_hashes_unchanged=True)
 atomic_json(ROOT/'results/summary.json',result);print(json.dumps(aggregate),flush=True)

if __name__=='__main__':asyncio.run(main())
