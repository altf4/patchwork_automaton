"""Independent arbitrary-checkpoint duel using the frozen production game path."""
import asyncio,json,hashlib,os,random,time
from pathlib import Path
from collections import Counter
from itertools import product
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent

def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

async def main():
 loop=asyncio.get_running_loop()
 def tick():
  if not loop.is_closed():loop.call_later(.002,tick)
 loop.call_later(.002,tick)
 from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
 from patchwork_automaton.neural.devices import configure_runtime,device_scope
 from patchwork_automaton.neural.standard_policy import StandardPolicy
 from patchwork_automaton.neural.inference_processes import weights_digest
 from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
 from patchwork_automaton.rl.hartford_evaluation import atomic_json,validate_row,summarize
 configure_runtime('cpu',hide_gpu=True)
 provenance=json.loads((ROOT/'provenance.json').read_text())
 for name,digest in provenance['files'].items():assert sha(ROOT/name)==digest,name
 assert not (ROOT/'results').exists(),'Refusing automatic replay or duplicate evaluation'
 (ROOT/'results/games').mkdir(parents=True)
 checkpoints={n:ROOT/f'checkpoints/round-{n:04d}/policy.keras' for n in (1,100)}
 with device_scope('cpu'):
  focal=StandardPolicy.load(checkpoints[100]).model
  opponent=StandardPolicy.load(checkpoints[1]).model
 original=[weights_digest(m.get_weights()) for m in (focal,opponent)]
 decks=tuple(HARTFORD_DECKS);seed=1912611020000;planned=[]
 for cell,(deck,other) in enumerate(product(decks,repeat=2)):
  for repeat in range(40):
   index=cell*40+repeat;seat=repeat%2;start=(repeat//2)%2;seating=[other,other];seating[seat]=deck
   planned.append(dict(index=index,seed=seed+index,pairing=sorted((deck,other),key=decks.index),decks=seating,learner_seat=seat,learner_deck=deck,opponent_deck=other,starting_player=f'P{start}',partition='evaluation',deck_catalog='hartford',behavior_version=100,opponent_kind='frozen_neural',opponent_version=1,opponent_checkpoint_sha256=sha(checkpoints[1])))
 assert len(planned)==len({g['index'] for g in planned})==len({g['seed'] for g in planned})==4000
 counts=Counter((g['learner_deck'],g['opponent_deck'],g['learner_seat'],g['starting_player']) for g in planned)
 assert len(counts)==400 and set(counts.values())=={10}
 random.Random(f'hartford-arbitrary-pair:10:1:{seed}').shuffle(planned)
 atomic_json(ROOT/'results/schedule.json',planned)
 atomic_json(ROOT/'results/manifest.json',dict(checkpoint_round=100,opponent_round=1,checkpoint_hashes={str(n):sha(p) for n,p in checkpoints.items()},seed=seed,games=4000,games_per_matchup=40,workers=48,learner_inference_processes=2,opponent_inference_processes=2,host='raytracer',policy='sampled temperature 1',game_timeout=20,max_turns=50,max_decisions=6000,training=False,matched_seed_comparison='checkpoint10-vs1-4000-20261101',source=provenance,schedule_sha256=sha(ROOT/'results/schedule.json')))
 expected={g['index']:g for g in planned};rows={};started=time.monotonic()
 collector=StandardSelfplayCollector(focal,opponent,workers=48,inference_processes=2,opponent_inference_processes=2)
 def persist(row):
  i=row['index'];assert i not in rows
  row=dict(row,actions=None)
  try:validate_row(row,expected[i],checkpoint_round=100)
  except BaseException:
   atomic_json(ROOT/f'results/failures/game-{i}.json',row);raise
  atomic_json(ROOT/f'results/games/game-{i}.json',row);rows[i]=row
  if len(rows)%100==0:
   event=dict(completed=len(rows),total=4000,elapsed_seconds=time.monotonic()-started,score=(sum(r['learner_won'] for r in rows.values())+.5*sum(r['draw'] for r in rows.values()))/len(rows));atomic_json(ROOT/'results/progress.json',event);print(json.dumps(event),flush=True)
 try:
  await collector.start(version=100,opponent_version=1)
  assert [collector.policy_digest,collector.opponent_digest]==original
  jobs=[dict(index=g['index'],seed=g['seed'],game=g) for g in planned]
  await collector.run_schedule(jobs,progress=persist,game_runner='standard_ppo',output=None,greedy=False,version=100,opponent_version=1,opponent_sha256=sha(checkpoints[1]),diagnostics=ROOT/'results/diagnostics',game_timeout=20,max_turns=50,max_decisions=6000)
  stats=collector.stats()
 finally:await collector.close()
 assert set(rows)==set(expected)
 assert [weights_digest(m.get_weights()) for m in (focal,opponent)]==original
 for name,digest in provenance['files'].items():assert sha(ROOT/name)==digest,name
 result=dict(status='complete',checkpoint_round=100,opponent_round=1,training=False,completed_at=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started,summary=summarize(rows.values(),decks),stats=stats,all_source_and_checkpoint_hashes_unchanged=True)
 atomic_json(ROOT/'results/summary.json',result)
 print(json.dumps({k:v for k,v in result['summary'].items() if k not in ('matchups','score_matrix','win_rate_matrix','deck_ids')}),flush=True)

if __name__=='__main__':asyncio.run(main())
