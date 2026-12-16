"""Post-hoc calibration and archetype checks. All arms are already frozen."""
from collections import Counter
from pathlib import Path
import time
import numpy as np

from controls import PUB, PRIVATE, setup
from ambiguity import equivalent_inputs
from summary import split
from patchwork_automaton.belief.hands import multiset_hits
from patchwork_automaton.belief.recognition.hands import STATS
from patchwork_automaton.belief.recognition.report import write, list_ids
from patchwork_automaton.belief.schema import read_json, digest, save_json
from patchwork_automaton.belief.shared.hands import sample_score
from patchwork_automaton.belief.shared.reference import decoder
from patchwork_automaton.belief.studies.core import Inputs
from patchwork_automaton.belief.studies.scoring import paired


def frequencies(observed, actual):
    """Independent Brier reconstruction using sorted name/count pairs per row."""
    n, k, width = observed.shape
    m = np.zeros((n,k+1),np.int32)
    hits = np.zeros_like(m)
    sizes = np.count_nonzero(actual,1)
    for i in range(n):
        target = Counter(actual[i, :sizes[i]])
        ordered = np.sort(observed[i], axis=1)
        # For each card, count worlds with at least 1, 2, ... copies.
        ids, enc = np.unique(ordered, return_inverse=True)
        stride = len(ids)
        counts = np.bincount((enc.reshape(k,width)+np.arange(k)[:,None]*stride).ravel(),
                             minlength=k*stride).reshape(k,stride)
        freq = (counts[:,:,None] >= np.arange(1,sizes[i]+1)).sum(0)
        positions = np.asarray([target.get(v,0) for v in ids])
        confirmed = np.arange(1,sizes[i]+1) <= positions[:,None]
        take = (freq>0) & (ids[:,None]>0)
        m[i] = np.bincount(freq[take], minlength=k+1)
        hits[i] = np.bincount(freq[take & confirmed], minlength=k+1)
        hits[i,0] = sizes[i] - hits[i].sum()
    p = np.arange(k+1)/k
    assert (hits >= 0).all() and (m[:,1:]>=hits[:,1:]).all()
    np.testing.assert_array_equal(m@np.arange(k+1), sizes*k)
    return m, hits, (sizes + m@(p*p) - 2*(hits@p))/sizes


def run():
    t = time.monotonic()
    d,f,engine,_,u = setup()
    assert read_json(PUB/'choices.json')['choices']==digest(PRIVATE/'choices.npz')
    assert read_json(PUB/'score.json')['scores']==digest(PRIVATE/'scores.npz')
    with np.load(PRIVATE/'scores.npz') as raw, np.load(PRIVATE/'choices.npz') as meta:
        scores = {k:raw[k] for k in raw.files}
        audit = {k[6:]:meta[k] for k in meta.files if k.startswith('audit_')}
        baseline = meta['id_current']
        revised = meta['id_score_first']
    groups = split(d,f,audit)
    choice = ('all','ever_none','ever_lands','ever_nonland','first_ever_none',
              'first_ever_lands','first_ever_nonland','with_game1','known','new','exact_short')
    families = engine.space.target(d)[d.game[f]]
    main = list_ids(d,f,'all')[0]
    equivalent = equivalent_inputs(d,f)
    block = np.array(max(equivalent,key=len))
    preds = np.load(PRIVATE/'predictions.npz')
    z = preds['z']
    assert np.allclose(z[block],z[block[0]],atol=1.e-5)
    true = Inputs.truth(d,f)
    common = dict(n=len(block),unique_mains=len(np.unique(main[block])),
                  unique_tagged_families=len(set(families[block]) - {-1}),
                  largest_main_count=max(Counter(main[block]).values()),
                  largest_family_count=max(Counter(families[block]).values()),
                  unknown_family=int((families[block]<0).sum()),
                  hand_size=int(np.count_nonzero(true[block[0]])),
                  no_observed_name=int(groups['ever_none'][block].sum()),
                  first_game=int(groups['first'][block].sum()),
                  current=float(scores['current_matched'][block].mean()),
                  true=float(scores['true_matched'][block].mean()))
    print('Largest indistinguishable group', common, flush=True)
    model = decoder(engine.net,engine.bank.cat)
    reliability, partition = [], []
    hand_size = np.count_nonzero(true,1)
    matches = d.g[d.game[f],1]
    for arm,index in [('true',None),('current',baseline),('score_first',revised)]:
        stats, hands = sample_score(d,f,model,z,u,index,return_samples=True)
        for key in STATS:
            np.testing.assert_array_equal(scores[arm+'_'+key], stats[key])
        overlap = np.empty(hands.shape[:2],float)
        for i in range(0,len(f),128):
            ss = slice(i,i+128)
            overlap[ss] = multiset_hits(hands[ss], true[ss])/hand_size[ss,None]
        np.testing.assert_allclose(overlap.mean(1),stats['matched'],atol=1e-12,rtol=0)
        m,y,brier = frequencies(hands,true)
        np.testing.assert_allclose(brier, stats['count_score'], atol=1e-12,rtol=0)
        print(arm,'reconfirmed, Brier verified', round(time.monotonic()-t,1), flush=True)
        if index is None:
            oracle = overlap
        else:
            tags = engine.bank.tags[index]
            defined = (tags>=0) & (families[:,None]>=0)
            same = (tags==families[:,None]) & defined
            others = (tags!=families[:,None]) & defined
            assert np.all(same.astype(int) + others + ~defined == 1)
        for group in choice:
            mask = groups[group]
            counts = m[mask].sum(0)
            correct = y[mask].sum(0)
            for lo,hi in [(1,1),(2,3),(4,6),(7,12),(13,19),(20,31),(32,44),(45,57),(58,64)]:
                at = np.arange(lo,hi+1)
                n = counts[at].sum()
                if n:
                    reliability.append(dict(arm=arm,group=group,lo=lo,hi=hi,draws=64,
                        events=n,mean_forecast=(at@counts[at])/(64*n),
                        observed=correct[at].sum()/n, positives_at_zero=correct[0],
                        all_positives=correct.sum()))
            if index is None:
                continue
            total = (oracle[mask]-overlap[mask]).mean()
            check = 0.
            for bucket,cond in [('matching',same),('different',others),('unlabelled',~defined)]:
                take = cond[mask]
                if not take.sum():
                    continue
                delta = ((oracle[mask]-overlap[mask])*take).mean(1)
                check += delta.mean()
                partition.append(dict(arm=arm,group=group,bucket=bucket,n=mask.sum(),
                    worlds=take.sum(), probability=take.mean(), matched=overlap[mask][take].mean(),
                    supplied=oracle[mask][take].mean(),share_of_gap=delta.mean()/total,
                    **paired(delta,matches[mask])))
            np.testing.assert_allclose(check,total,atol=1.e-12,rtol=0)
    write(PUB/'reliability.csv',reliability)
    write(PUB/'families.csv',partition)
    for row in partition:
        if row['arm']=='current' and row['group'] in ('all','ever_none','ever_lands','ever_nonland'):
            print(row['group'],row['bucket'],*[round(float(row[k]),4) for k in
                  ('probability','matched','supplied','share_of_gap')])
    save_json(PUB/'inspection.json',dict(
        code=digest(Path(__file__)), summary=digest(PUB/'summary.json'),
        ambiguity=digest(PUB/'ambiguity.json'), largest_group=common,
        brier_reconstructed=True, repeated_arms=['current','score_first','true'],
        csv={k:digest(PUB/k) for k in ['families.csv','reliability.csv']},
        seconds=time.monotonic()-t))


if __name__=='__main__':
    run()
