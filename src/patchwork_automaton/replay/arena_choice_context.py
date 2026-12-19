"""Recover explicitly revealed prompt objects from earlier original log frames.

The native archive's conservative zone filter omits visible search candidates
inside hidden library zones. This small sidecar repairs those views without
repacking the lossless archive, using no future frame or chosen-response ID.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import time

from .arena_native import State, blocks, VISIBLE_FACEDOWN
from .arena_decisions import _INBOUND, _OUTBOUND, _visible


def candidate_ids(prompt):
    result=set()
    def walk(value,path=''):
        if isinstance(value,list):
            for item in value:walk(item,path)
        elif isinstance(value,dict):
            for name,item in value.items():
                if name in ('targetInstanceId','attackerInstanceId','blockerInstanceId','srcInstanceId','objectInstance') and type(item)is int:
                    result.add(item)
                if name in ('instanceIds','attackerInstanceIds') and isinstance(item,list):result.update(item)
                if name=='ids' and isinstance(item,list) and (value.get('idType')=='IdType_InstanceId' or any(t in path for t in ('group','Group','search','Search','orderReq'))):result.update(item)
                if name in ('groups','groupSpecs') and value.get('isFacedown'):continue
                if isinstance(item,(dict,list)):walk(item,path+'.'+name)
    walk(prompt or {})
    return {i for i in result if type(i)is int and i>2}


def recover(task):
    source,root,originals=task
    with (Path(root)/'arena-native-replays.jsonl.gz').open('rb') as f:
        f.seek(source['archive_offset']);doc=json.loads(gzip.decompress(f.read(source['archive_bytes'])))
    wanted={}
    for row in doc['responses']:
        if row['prompt'] is None:continue
        known={o['instanceId'] for o in doc['observations'][row['observation']].get('gameObjects',[])}
        missing=candidate_ids(doc['prompts'][row['prompt']])-known
        if missing:wanted[row['block_index']]=(row,missing)
    if not wanted:return None
    path=Path(originals)/source['file'];raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=source['sha256']:raise ValueError('Original source changed: '+str(path))
    capture=json.loads(gzip.decompress(raw));state=State();counts=Counter();result={};cache={}
    keys={ (r['match_id'],r['game_number'],r['game_state_id'],r['seat']) for r,_ in wanted.values()}
    def visible(ids,seat,objects,zones):
        values=[]
        for identifier in sorted(ids):
            obj=objects.get(identifier)
            if obj is None or not _visible(obj,seat):continue
            if obj.get('isFacedown') and seat not in obj.get('viewers',[]):
                obj={k:v for k,v in obj.items() if k in VISIBLE_FACEDOWN}
            value={k:deepcopy(v) for k,v in obj.items() if k!='viewers'}
            value['_native_zone']=zones.get(obj.get('zoneId'),{}).get('type','').removeprefix('ZoneType_')
            values.append(value)
        return values
    for block_index,direction,block,text in blocks(capture['log']):
        if direction==_INBOUND:
            if block is None:
                state.invalidate();continue
            messages=block.get('greToClientEvent',{}).get('greToClientMessages',[])
            for message in messages:
                payload=message.get('gameStateMessage')
                if not isinstance(payload,dict):continue
                try:state.apply(payload,counts)
                except (KeyError,ValueError,AttributeError,TypeError):state.invalidate();continue
                for match,number,state_id,seat in keys:
                    if (match,number,state_id)==(state.match_id,state.game_number,state.state_id):
                        recipients=message.get('systemSeatIds',[])
                        if recipients and seat not in recipients:continue
                        needed=set().union(*(ids for row,ids in wanted.values() if (row['match_id'],row['game_number'],row['game_state_id'],row['seat'])==(match,number,state_id,seat)))
                        cache[(match,number,state_id,seat)]=visible(needed,seat,state.objects,state.zones)
        if direction==_OUTBOUND and block_index in wanted:
            row,ids=wanted[block_index]
            k=(row['match_id'],row['game_number'],row['game_state_id'],row['seat'])
            objects=cache.get(k,[])
            objects=[o for o in objects if o['instanceId'] in ids]
            if objects:result[row['index']]=objects
    return dict(capture=source['index'],source_sha256=source['sha256'],rows=result) if result else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('originals',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=6);args=parser.parse_args()
    sources=[json.loads(line) for line in gzip.open(args.root/'captures.jsonl.gz','rt')]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError(args.output)
    temporary=args.output.with_suffix('.partial');started=last=time.monotonic();captures=rows=objects=0
    with ProcessPoolExecutor(args.workers) as pool,gzip.open(temporary,'wt',compresslevel=6) as out:
        tasks=iter((s,str(args.root),str(args.originals)) for s in sources)
        pending=[pool.submit(recover,next(tasks)) for _ in range(min(len(sources),args.workers*2))]
        for index in range(len(sources)):
            result=pending.pop(0).result()
            if result:
                out.write(json.dumps(result,separators=(',',':'))+'\n');captures+=1;rows+=len(result['rows']);objects+=sum(map(len,result['rows'].values()))
            task=next(tasks,None)
            if task:pending.append(pool.submit(recover,task))
            if time.monotonic()-last>30:
                print(json.dumps(dict(checked=index+1,total=len(sources),repaired_captures=captures,rows=rows,objects=objects,seconds=round(time.monotonic()-started))),flush=True);last=time.monotonic()
    temporary.replace(args.output)
    print(json.dumps(dict(complete=True,captures=captures,rows=rows,objects=objects,sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())),flush=True)


if __name__=='__main__':main()
