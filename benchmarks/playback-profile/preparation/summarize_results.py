"""Combine preparation profile and parser-only comparison evidence."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
profile=json.loads((root/'profile/profile/summary.json').read_text())
breakdown=json.loads((root/'profile/breakdown.json').read_text())
full=json.loads((root/'parser-full/manifest.json').read_text())
control=json.loads((root/'parser-reference-repeat/manifest.json').read_text())
lockstep=json.loads((root/'lockstep.json').read_text())
assert full['status']==control['status']==lockstep['status']=='complete'
phases={key:[x for x in full['phases'] if x['configuration']==key] for key in ('python','native_parser')}
result={'profile':breakdown,'comparison':{},'pairs':[],'lockstep':{k:lockstep[k] for k in ('views','decisions','encoded_decisions','action_kinds','decision_kinds')},
        'python_repeat_control':control['comparisons'][0]['trajectory']}
for name,rows in phases.items():
    games=sum(x['games'] for x in rows);seconds=sum(x['wall_seconds'] for x in rows)
    result['comparison'][name]={'games':games,'wall_seconds':seconds,'games_per_minute':60*games/seconds}
result['comparison']['native_throughput_change_percent']=100*(result['comparison']['native_parser']['games_per_minute']/result['comparison']['python']['games_per_minute']-1)
for comp in full['comparisons']:
    pair=comp['pair']; rows={x['configuration']:x for x in full['phases'] if x['pair']==pair}
    result['pairs'].append(dict(pair=pair,python_games_per_minute=rows['python']['games_per_minute'],
        native_games_per_minute=rows['native_parser']['games_per_minute'],matching_games=comp['matching'],
        total_games=comp['games'],trajectory=comp['trajectory']))
result['comparison']['matched_game_summaries']=sum(p['matching_games'] for p in result['pairs'])
result['comparison']['compared_complete_games']=sum(p['trajectory']['compared_games'] for p in result['pairs'])
result['comparison']['compared_feature_records']=sum(p['trajectory']['records'] for p in result['pairs'])
result['comparison']['feature_mismatch_count']=sum(p['trajectory']['feature_mismatch_count'] for p in result['pairs'])
result['comparison']['memory_mismatch_count']=sum(p['trajectory']['memory_mismatch_count'] for p in result['pairs'])
result['comparison']['output_mismatch_count']=sum(p['trajectory']['output_mismatch_count'] for p in result['pairs'])
result['comparison']['max_abs_memory_error']=max(p['trajectory']['max_abs_memory_error'] for p in result['pairs'])
result['comparison']['max_abs_value_error']=max(p['trajectory']['max_abs_value_error'] for p in result['pairs'])
result['comparison']['max_abs_logp_error']=max(p['trajectory']['max_abs_logp_error'] for p in result['pairs'])
(root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['comparison'],indent=2))
