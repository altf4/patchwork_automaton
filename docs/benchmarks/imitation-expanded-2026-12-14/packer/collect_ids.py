"""Collect only contributing training captures. Extract named Arena cards without using validation examples."""
import os,sys,time,gzip,hashlib,orjson,numpy as np
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
P=Path('..');N=P/'native'
def load(p):
    return orjson.loads(gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes())
def scan(i):
    raw=load(P/'raw'/names[i])
    decks=sorted(raw['decks'],key=lambda x:x['game'])
    initial=set(decks[0]['deck']['mainDeck'])
    main=set();side=set();visible=set();cast=set();other=set();title=set()
    for r in decks:
        b=r['deck'];main.update(b['mainDeck'])
        for key in ('sideboard','commanders','wishboard'):
            side.update(b.get(key) or [])
        if b.get('companionGRPId'):side.add(b['companionGRPId'])
    for chunk in raw['log'].split('[UnityCrossThreadLogger]')[1:]:
        if '"grpId"' not in chunk:continue
        header,_,body=chunk.partition('\n')
        tp=header.rstrip().rsplit(': ',1)[-1]
        if tp not in ('GreToClientEvent','ClientToGremessage','ClientToGreMessage'):continue
        try:msg=orjson.loads(body)
        except orjson.JSONDecodeError:
            import json
            try:msg=json.JSONDecoder().raw_decode(body.lstrip())[0]
            except ValueError:continue
        if not isinstance(msg,dict):continue
        if tp.startswith('Client'):
            for a in (msg.get('payload') or {}).get('performActionResp',{}).get('actions',[]):
                if a.get('grpId') and a.get('actionType','').startswith('ActionType_Cast'):cast.add(a['grpId'])
            continue
        for event in msg.get('greToClientEvent',{}).get('greToClientMessages',[]):
            if not isinstance(event,dict):continue
            for obj in (event.get('gameStateMessage') or {}).get('gameObjects',[]):
                typ=obj.get('type','')
                gid=obj.get('grpId')
                if not gid or obj.get('hideInfo') or obj.get('faceDown') or obj.get('face_down') or obj.get('visibility')=='Visibility_Hidden':continue
                if typ in ('GameObjectType_Card','GameObjectType_SplitCard','GameObjectType_ModalDoubleFacedCard','GameObjectType_DoubleFacedCard'):
                    visible.add(gid)
                    if obj.get('name'):title.add((gid,obj['name']))
                elif typ not in ('GameObjectType_Ability','GameObjectType_Trigger','GameObjectType_ActivatedAbility','GameObjectType_TriggeredAbility'):
                    other.add((typ,gid))
    return (i,initial,main,side,visible,cast,other,title)
if __name__=='__main__':
    t=time.monotonic()
    names=(P/'raw-files.txt').read_text().splitlines()
    assert len(names)==150047 and hashlib.sha256((P/'raw-files.txt').read_bytes()).hexdigest()==load(P/'preparation.json')['raw_file_list_sha256']
    parts=np.load(N/'capture_partitions.npy')
    ids=[int(i) for role,i,part,n,w in (l.split() for l in (P/'expanded-pool/arrays.tsv').read_text().splitlines()) if role=='expanded' and int(part)==0 and int(w)>0]
    assert len(set(ids))==len(ids)==119581 and not np.any(parts[ids])
    counts={k:Counter() for k in ('initial','main','side','seen','cast','other','title')}
    with gzip.open('train-ids.jsonl.gz','wb',compresslevel=1) as f,ProcessPoolExecutor(12,mp_context=mp.get_context('fork')) as pool:
        for n,row in enumerate(pool.map(scan,ids,chunksize=24),1):
            for k,z in zip(counts,row[1:]):counts[k].update(z)
            f.write(orjson.dumps([row[0]]+[sorted(q) for q in row[1:6]])+b'\n')
            if n%10000==0 or n==1000: print(n,round(time.monotonic()-t,1),{k:len(v) for k,v in counts.items()},flush=True)
    obj={k:sorted(v.items()) for k,v in counts.items()}
    Path('all-ids.json').write_bytes(orjson.dumps(obj))
    print('done',n,round(time.monotonic()-t,1),{k:len(v) for k,v in counts.items()})
