import json
from pathlib import Path
import sys

HERE = Path('/home/altf4/Code/mtgo-bot/patchwork_automaton/docs/benchmarks/hartford-identity-adam-ab-2026-11-05')
sys.path.insert(0, str(HERE))
from monitor import fetch, store

launch = json.loads((HERE / 'launch.json').read_text())
code = r'''
import json,sys,hashlib
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
launch=json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,str(Path(launch['project'])/'scripts/hartford-adam-ab'))
from audit_training import read,sha,validate_initial,finite_checkpoint,check_finite_metrics,audit_schedules
from examples.train_hartford_ppo import checkpoint_hashes,planned_training
from patchwork_automaton.rl.standard_ppo import validate_collection
guard=read(Path(launch['guard'])/'guard-status.json')
command=read(Path(launch['control'])/'command.json')
if (command!=launch['command_argv'] or guard['command']!=command
    or guard['command_sha256']!=hashlib.sha256(json.dumps(command,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    or guard['limits']!=dict(check_seconds=2,memory_grace_seconds=5.,min_available_mib=1536.,terminate_grace_seconds=15)
    or sha(Path(launch['project'])/'scripts/guard-hartford-run.py')!=guard['supervisor_sha256']):
 raise ValueError('Active guard or command integrity mismatch')
if audit_schedules(launch)!=launch['schedule_audit']: raise ValueError('Collection schedule changed')
arms={}
for name,arm in launch['arms'].items():
 root=Path(arm['output']);config=arm['config'];report=read(root/'report.json')
 initial=validate_initial(launch,name);previous=initial;seen=set();totals=Counter();rows=[]
 if report['config']!=config: raise ValueError('Report config mismatch')
 for number,result in enumerate(report['rounds'],1):
  cp=root/'checkpoints'/f'round-{number:04d}'
  if checkpoint_hashes(cp)!=report['checkpoints'][str(number)]: raise ValueError('Committed checkpoint hash mismatch')
  finite_checkpoint(cp,root/'checkpoints/round-0000');state=read(cp/'state.json')
  if state['round']!=number or state['round_result']!=result or state['config']!=config: raise ValueError('Committed state/report mismatch')
  if sha(result['games_file'])!=result['games_sha256']: raise ValueError('Committed games changed')
  update=result['update'];check_finite_metrics(update);check_finite_metrics(result['validation'])
  for field,delta in [('optimizer_steps','accepted_steps'),('critic_optimizer_steps','critic_steps')]:
   if state[field]!=previous[field]+update[delta] or state[field]!=update[field]: raise ValueError('Adam counter discontinuity')
  planned=planned_training(config,number)
  for game in planned:
   if game['opponent_kind']=='frozen_neural':
    version=str(game['opponent_version']);external=config['fork']['external_opponents'].get(version)
    game['opponent_checkpoint_sha256']=(external['hashes'] if external else report['checkpoints'][version])['policy.keras']
  games=read(result['games_file']);validate_collection(games,planned,number-1)
  if len(games)!=5000 or Counter(g['partition'] for g in games)!={'training':4000,'validation':1000}: raise ValueError('Game quotas changed')
  for g in games:
   if g['seed'] in seen: raise ValueError('Duplicated committed game')
   seen.add(g['seed'])
   if g.get('adjudicated'): totals[g['reason']]+=1
  rows.append(dict(round=number,collection_seconds=result['collection_seconds'],update_seconds=result['update_seconds'],validation_seconds=result['validation_seconds'],rejected_epochs=update['rejected_epochs'],exact_kl=update['exact_kl'],max_state_kl=update['max_state_kl'],holdout_value_mse_before=result['validation']['value_before']['mse'],holdout_value_mse_after=result['validation']['value_after']['mse']))
  previous=state
 if report.get('error') or list(root.glob('rollouts/round-*/failures/*.json')): raise ValueError('Active training failure')
 arms[name]=dict(committed_checkpoints=len(rows),committed_games=len(seen),all_model_optimizer_rng_finite=True,all_saved_optimizer_steps_continuous=True,initial_steps={k:initial[k] for k in ('optimizer_steps','critic_optimizer_steps')},current_steps={k:previous[k] for k in ('optimizer_steps','critic_optimizer_steps')},adjudications=dict(totals),rounds=rows)
print(json.dumps(dict(passed=True,observed_at=datetime.now(timezone.utc).isoformat(),active_guard_verified=True,arms=arms),allow_nan=False))
'''
result = fetch(launch, [launch['remote']['venv_python'], '-c', code, launch['remote_launch']], timeout=180)
stamp = result['observed_at'].replace(':','').replace('-','').replace('+','_')
store(HERE / 'monitor-history' / (stamp + '-committed-health-audit.json'), result)
store(HERE / 'latest-committed-health-audit.json', result)
print(json.dumps(result, indent=2))
