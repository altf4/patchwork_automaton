"""Read-only 100k-versus-every-10k checkpoint panel, including a self-match control."""
import asyncio,gc,hashlib,json,random,time
from pathlib import Path
from itertools import product
from collections import Counter
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
OPPONENTS=tuple(range(10,101,10))
SEED=1912611020000

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def schedule(decks,opponent,opponent_sha):
 rows=[]
 for cell,(deck,other) in enumerate(product(decks,repeat=2)):
  for repeat in range(40):
   offset=cell*40+repeat;index=(opponent//10-1)*4000+offset;seat=repeat%2;seating=[other,other];seating[seat]=deck
   rows.append(dict(index=index,seed=SEED+offset,pairing=sorted((deck,other),key=decks.index),decks=seating,learner_seat=seat,learner_deck=deck,opponent_deck=other,starting_player=f'P{(repeat//2)%2}',partition='evaluation',deck_catalog='hartford',behavior_version=100,opponent_kind='frozen_neural',opponent_version=opponent,opponent_checkpoint_sha256=opponent_sha))
 random.Random(f'hartford-learning-path:{SEED}').shuffle(rows)
 return rows

def validate_schedule(decks,plans):
 indices=set();canonical=None
 for n,rows in plans.items():
  assert len(rows)==4000
  strata=Counter((r['learner_deck'],r['opponent_deck'],r['learner_seat'],r['starting_player']) for r in rows)
  assert len(strata)==400 and set(strata.values())=={10}
  assert len({r['seed'] for r in rows})==4000
  for row in rows:assert row['index'] not in indices;indices.add(row['index']);assert row['opponent_version']==n
  common=[(r['seed'],r['learner_deck'],r['opponent_deck'],r['learner_seat'],r['starting_player']) for r in rows]
  if canonical is None:canonical=common
  else:assert common==canonical
 assert len(indices)==len(plans)*4000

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
 def verify_files():
  for name,want in provenance['files'].items():assert sha(ROOT/name)==want,name
 verify_files()
 assert not (ROOT/'results').exists(),'Refusing duplicate evaluation or automatic replay'
 (ROOT/'results').mkdir()
 paths={n:ROOT/f'checkpoints/round-{n:04d}/policy.keras' for n in OPPONENTS}
 plans={n:schedule(tuple(HARTFORD_DECKS),n,sha(paths[n])) for n in OPPONENTS};validate_schedule(tuple(HARTFORD_DECKS),plans)
 atomic_json(ROOT/'results/manifest.json',dict(focal_checkpoint=100,opponent_checkpoints=list(OPPONENTS),self_match_control=100,games_per_comparison=4000,total_games=40000,games_per_ordered_matchup=40,ordered_matchups=100,policy='sampled temperature 1',game_timeout=20,max_turns=50,max_decisions=6000,workers=48,learner_inference_processes=2,opponent_inference_processes=2,seed=SEED,matched_seeds_across_comparisons=True,training=False,source=provenance))
 with device_scope('cpu'):
  model=StandardPolicy.load(paths[100]).model
  opponent_model=StandardPolicy.load(paths[10]).model
 focal_digest=weights_digest(model.get_weights());collector=StandardSelfplayCollector(model,opponent_model,workers=48,inference_processes=2,opponent_inference_processes=2)
 completed={};started=time.monotonic()
 def progress(n,count,phase='games'):
  event=dict(phase=phase,focal_checkpoint=100,opponent_checkpoint=n,completed_comparisons=len(completed),completed_in_comparison=count,games_per_comparison=4000,total_completed=len(completed)*4000+count,total_games=40000,elapsed_seconds=time.monotonic()-started)
  atomic_json(ROOT/'results/progress.json',event);print(json.dumps(event),flush=True)
 try:
  await collector.start(version=100,opponent_version=10)
  for n in OPPONENTS:
   verify_files();rows={};planned=plans[n];by_id={r['index']:r for r in planned};directory=ROOT/f'results/opponent-{n:04d}';directory.mkdir()
   atomic_json(directory/'schedule.json',planned)
   if n!=10:
    with device_scope('cpu'):
     loaded=StandardPolicy.load(paths[n]).model;opponent_model.set_weights(loaded.get_weights())
    del loaded;gc.collect();await collector.sync_opponent(opponent_model,n)
   opponent_digest=weights_digest(opponent_model.get_weights())
   assert collector.policy_digest==focal_digest and collector.opponent_digest==opponent_digest
   if n==100:assert opponent_digest==focal_digest,'Self-match checkpoint mismatch'
   begin=time.monotonic();progress(n,0)
   def persist(row):
    index=row['index'];assert index not in rows;row=dict(row,actions=None)
    try:validate_row(row,by_id[index],checkpoint_round=100)
    except BaseException:
     atomic_json(directory/f'failures/game-{index}.json',row);raise
    atomic_json(directory/f'games/game-{index}.json',row);rows[index]=row
    if len(rows)%100==0:progress(n,len(rows))
   await collector.run_schedule([dict(index=r['index'],seed=r['seed'],game=r) for r in planned],progress=persist,game_runner='standard_ppo',version=100,opponent_version=n,opponent_sha256=sha(paths[n]),output=None,greedy=False,diagnostics=directory/'diagnostics',game_timeout=20,max_turns=50,max_decisions=6000)
   assert set(rows)==set(by_id);assert weights_digest(model.get_weights())==focal_digest;assert weights_digest(opponent_model.get_weights())==opponent_digest;verify_files()
   result=dict(status='complete',checkpoint_round=100,opponent_round=n,summary=summarize(rows.values(),tuple(HARTFORD_DECKS)),seconds=time.monotonic()-begin,training=False,checkpoint_sha256=sha(paths[100]),opponent_sha256=sha(paths[n]))
   atomic_json(directory/'summary.json',result);completed[str(n)]=result
   atomic_json(ROOT/'results/summary.json',dict(status='running',complete=False,focal_checkpoint=100,completed_comparisons=completed,total_games=len(completed)*4000,expected_games=40000))
   progress(n,0,'comparison_complete')
 finally:await collector.close()
 verify_files();assert set(completed)==set(map(str,OPPONENTS))
 final=dict(status='complete',complete=True,focal_checkpoint=100,opponent_checkpoints=list(OPPONENTS),self_match_control=100,comparisons=completed,total_games=40000,expected_games=40000,completed_at=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started,all_source_and_checkpoint_hashes_unchanged=True,training=False)
 atomic_json(ROOT/'results/summary.json',final);progress(100,0,'complete')

if __name__=='__main__':asyncio.run(main())
