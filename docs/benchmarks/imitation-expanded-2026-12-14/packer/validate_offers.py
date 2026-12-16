"""Compare legal card offers to actual replay objects where both are present. Never use the chosen action."""
from collect_ids import *
import json
lookup=load(Path("input/arena-card-map.json"))
counts=Counter()
missing=Counter()
fd=os.open(N/'arena-native-replays.jsonl.gz',os.O_RDONLY)
for l in gzip.open(N/'captures.jsonl.gz'):
    c=orjson.loads(l)
    if c['index']>=512:break
    d=orjson.loads(gzip.decompress(os.pread(fd,c['archive_bytes'],c['archive_offset'])))
    for r in d['responses']:
        if r.get('prompt') is None or r.get('observation') is None or r['response_type']!='ClientMessageType_PerformActionResp':continue
        o=d['observations'][r['observation']];p=d['prompts'][r['prompt']]
        if p.get('systemSeatIds')!=[r['seat']] or r['seat']!=o.get('recordingSeat') or p.get('gameStateId')!=r.get('game_state_id') or p.get('msgId')!=r['response'].get('respId'):continue
        obj={x['instanceId']:x for x in o['gameObjects']}
        acts=p.get('actionsAvailableReq',{}).get('actions',[])
        for a in acts:
            typ=a.get('actionType')
            if typ not in ('ActionType_Cast','ActionType_Play','ActionType_CastLeftRoom','ActionType_CastRightRoom'):continue
            i=a.get('instanceId');g=a.get('grpId')
            if not i or not g:continue
            k=typ+' / '
            if any(b.get('instanceId')==i and b.get('grpId')!=g for b in acts):k+='conflicting / '
            if a.get('facetId',i)!=i:k+='other facet / '
            if i in obj:
                actual=obj[i].get('grpId')
                counts[k+('match' if actual==g else 'name only' if lookup.get(str(g)) and lookup.get(str(g))==lookup.get(str(actual)) else 'mismatch')]+=1
            elif not o['stateComplete']:
                missing[k+('known' if str(g) in lookup else 'unknown')]+=1
print(counts,missing)
Path('offer-consistency.json').write_text(json.dumps(dict(present=counts,absent=missing),indent=2)+'\n')
