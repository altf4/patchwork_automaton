"""Check mirrored games and sensitivity to incomplete results in both 150k-versus-30k runs."""
from pathlib import Path
from collections import Counter, defaultdict
import gzip
import json
import hashlib
import math
import sys
import os

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent.parent/'expanded-pool/games-32'
NEW=ROOT/'head-to-head'
def read(path):
    return json.loads(path.read_bytes())
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def serialized(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def scores(path,plan):
    result={}
    proof=read(path/'verification.json')
    summary=read(path/'summary.json')
    assert proof['verified_games']==10000 and proof['verified_deals']==2500 and proof['equal_exposure']
    assert proof['saved_game_file_sha256']==digest(path/'games.jsonl.gz')
    assert proof['summary_sha256']==digest(path/'summary.json')
    with gzip.open(path/'games.jsonl.gz','rt') as f:
        for line in f:
            data=json.loads(line)
            r=data['row']
            i=r['index']
            assert data['sha256']==serialized(r) and i not in result
            assert r['learner_checkpoint_sha256']==summary['candidate_sha256']
            assert all(r[k]==v for k,v in plan[i].items() if k!='learner_checkpoint_sha256')
            if r.get('reason') or r.get('adjudicated') or r['status'] in ('error','cutoff'):
                result[i]=None
            elif r['draw']:
                assert r['status']=='draw' and r['winner_seat'] is None
                result[i]=1
            else:
                assert r['winner_seat'] in (0,1) and r['learner_won']==(r['winner_seat']==r['learner_seat'])
                result[i]=2*int(r['learner_won'])
    assert result.keys()==plan.keys()
    assert Counter(result.values())==Counter({None:summary['incomplete'],0:summary['old_wins'],1:summary['natural_draws'],2:summary['new_wins']})
    return result

def compare(plan,prior,new):
    by_deal=defaultdict(list)
    for i,g in plan.items():by_deal[g['block_id']].append(i)
    assert len(by_deal)==2500 and all(len(ids)==4 and {(plan[i]['learner_seat'],plan[i]['starting_player']) for i in ids}=={(s,t) for s in (0,1) for t in ('P0','P1')} for ids in by_deal.values())
    complete={i for i in plan if prior[i] is not None and new[i] is not None}
    complete_quartets={i for ids in by_deal.values() if complete.issuperset(ids) for i in ids}
    def rates(subset):
        def get(x):return 1 if x is None else x
        def score(w):return sum(get(w[i]) for i in subset)/(2*len(subset))
        # Preserve all four assignments of each deal when resampling, even if only some qualified.
        blocks=Counter()
        for ids in by_deal.values():
            selected=[i for i in ids if i in subset]
            blocks[(len(selected),sum(get(new[i])-get(prior[i]) for i in selected))]+=1
        vectors=np.asarray(list(blocks))
        probs=np.asarray(list(blocks.values()))/len(by_deal)
        samples=np.random.default_rng(20261214).multinomial(len(by_deal),probs,size=10000)@vectors
        ci=np.quantile(samples[:,1]/(2*samples[:,0]),[.025,.975])
        return dict(games=len(subset),previous=score(prior),refreshed=score(new),
                    change=score(new)-score(prior),change_ci95=ci.tolist())
    return dict(all_scheduled=rates(set(plan)),finished_in_both=rates(complete),
                all_four_finished_in_both=rates(complete_quartets),
                note='All scheduled games score incomplete results and draws as half. The other two comparisons exclude unfinished games or deals in either run. These subsets can favor shorter games. Intervals resample whole deals.')
if __name__=='__main__':
    test=sys.argv[1:]==['--self-test']
    p={r['index']:r for r in read(OLD/'schedule.json')}
    assert len(p)==10000
    old=scores(OLD,p)
    new=scores(NEW,p) if not test else old
    out=compare(p,old,new)
    if test:
        assert out['all_scheduled']['previous']==0.4306 and out['all_four_finished_in_both']['change_ci95']==[0.,0.]
    else:
        ver=read(NEW/'verification.json')
        assert math.isclose(out['all_scheduled']['change'],ver['paired_comparison']['change'],abs_tol=1e-12)
        (NEW/'paired-check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))
