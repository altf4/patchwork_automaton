"""Validate matched replay inputs and summarize reader comparison."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAMES=('baseline-1','native-1','single-1','single-2','native-2','baseline-2')


def load(name):
 p=ROOT/'results'/name
 d=json.loads((p/'report.json').read_text());g=json.loads((p/'guard-status.json').read_text())
 assert d['status']=='complete' and g['status']=='exited' and g['exit_code']==0
 assert d['training_games']==800 and d['training_samples']==64888 and d['validation_games_excluded']==200
 assert all(d[k] for k in ('checkpoint_unchanged','games_unchanged','trajectories_unchanged','source_unchanged','experimental_files_unchanged'))
 assert d['reader']==name.rsplit('-',1)[0] and not d['audit_batches']
 rr=d['result']['pipeline']['numerical_reader']
 assert rr['workers']==(1 if d['reader']=='single' else 4)
 if d['reader']=='native':assert rr['implementation']=='benchmark-native-coalesced'
 if d['reader']=='single':assert rr['implementation']=='benchmark-single-worker'
 vals=[]
 for line in (p/'run.log').read_text().splitlines():
  try:v=json.loads(line).get('update',{})
  except ValueError:continue
  if v.get('phase')=='guard_result':vals.append({k:v[k] for k in ('epoch','attempt','accepted','reasons','mean_kl','max_state_kl')})
 samples=list(csv.reader((p/'nvidia-smi.csv').open()));usage=[int(r[1]) for r in samples if len(r)>3 and r[1].strip().isdigit()]
 memory=[json.loads(s) for s in (p/'host-memory-samples.jsonl').read_text().splitlines()]
 return d,vals,dict(gpu_mean_percent=statistics.mean(usage),gpu_samples=len(usage),min_host_available_gib=min(x['available_bytes'] for x in memory)/1024**3)


def main():
 items={n:load(n) for n in NAMES};ref=items['baseline-1'][0]
 for name,(d,_,_) in items.items():
  for key in ('initial','checkpoint_sha256','trajectory_sha256','games_sha256','source_files','experimental_files','config','pipeline','script_sha256'):
   assert d[key]==ref[key],(name,key)
  assert d['final']['rng']==ref['final']['rng'],name
 guard_ref=[(x['epoch'],x['attempt'],x['accepted'],x['reasons']) for x in items['baseline-1'][1]]
 phases={};groups={}
 for name,(d,guards,telemetry) in items.items():
  timing=d['result']['pipeline']['timing'];rr=d['result']['pipeline']['numerical_reader']
  phases[name]=dict(seconds=d['update_seconds'],actor_steps=d['result']['accepted_steps'],critic_steps=d['result']['critic_steps'],
   rejected_epochs=d['result']['rejected_epochs'],actor_wait_seconds=timing['actor_input_wait_seconds'],
   actor_step_seconds=timing['actor_step_seconds'],measurement_seconds=timing['measurement_seconds'],
   packing_seconds=timing['packing_seconds'],reader_gather_seconds=rr['gather_seconds'],
   reader_calls=rr['calls'],reader_bytes=rr['bytes'],guard_decisions=guards,
   guard_sequence_matches_baseline=[(x['epoch'],x['attempt'],x['accepted'],x['reasons']) for x in guards]==guard_ref,
   final_model_sha256=d['final']['model'],final_actor_optimizer_sha256=d['final']['actor_optimizer'],
   final_critic_optimizer_sha256=d['final']['critic_optimizer'],telemetry=telemetry)
 for name in ('baseline','single','native'):
  seconds=[phases[f'{name}-{i}']['seconds'] for i in (1,2)]
  groups[name]=dict(seconds=seconds,mean_seconds=statistics.mean(seconds),min_seconds=min(seconds),max_seconds=max(seconds))
 base=groups['baseline']['mean_seconds']
 for name in ('single','native'):
  s=groups[name]['mean_seconds'];groups[name]['elapsed_reduction_percent']=100*(1-s/base)
  groups[name]['update_throughput_increase_percent']=100*(base/s-1)
 audit=json.loads((ROOT/'results'/'audit'/'report.json').read_text())
 audit_guard=json.loads((ROOT/'results'/'audit'/'guard-status.json').read_text())
 assert audit['status']=='complete' and audit_guard['status']=='exited' and audit_guard['exit_code']==0
 assert audit['audit_batches'] and audit['audit']['batches']>0 and audit['audit']['fields']>0
 for key in ('initial','checkpoint_sha256','trajectory_sha256','games_sha256','source_files','experimental_files','config','pipeline'):
  assert audit[key]==ref[key],('audit',key)
 assert all(audit[k] for k in ('checkpoint_unchanged','games_unchanged','trajectories_unchanged','source_unchanged','experimental_files_unchanged'))
 probe=json.loads((ROOT/'results'/'probe-workers'/'report.json').read_text())
 assert probe['status']=='complete' and probe['bitwise_checks']==450 and probe['samples']==64888
 arrays=json.loads((ROOT/'results'/'array-comparisons.json').read_text())
 output=dict(status='complete',order=list(NAMES),samples=ref['training_samples'],games=ref['training_games'],
  checkpoint_sha256=ref['checkpoint_sha256']['policy.keras'],identical_initial_state=True,phases=phases,groups=groups,
  all_guard_sequences_match=all(p['guard_sequence_matches_baseline'] for p in phases.values()),
  audit=dict(batches=audit['audit']['batches'],fields=audit['audit']['fields'],
             accepted_steps=audit['result']['accepted_steps'],critic_steps=audit['result']['critic_steps'],rejections=audit['result']['rejected_epochs']),
  microbenchmark=probe['cases'],array_comparisons=arrays)
 (ROOT/'results'/'summary.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
 print(json.dumps(output,indent=2,sort_keys=True))
if __name__=='__main__':main()
