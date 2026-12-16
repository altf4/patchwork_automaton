"""Explore indistinguishable observer inputs after the five comparisons."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from summary import read, split
from controls import PUB
from patchwork_automaton.belief.recognition.report import list_ids, write
from patchwork_automaton.belief.schema import digest, save_json
from patchwork_automaton.belief.shared.predict import frame_inputs
from patchwork_automaton.belief.studies.core import Inputs


def equivalent_inputs(d, f):
    """Compare exact input bytes, stripping only batch indices and padding."""
    groups = defaultdict(list)
    for lo in range(0, len(f), 128):
        subset = f[lo:lo+128]
        x = frame_inputs(d, subset)
        for j, frame in enumerate(subset):
            assert x['at'][j,0] == j
            prefix = x['events'][j,:int(x['at'][j,1])+1]
            board = x['objects'][x['owner']==j]
            # Preserve array boundaries, the complete event sequence, object
            # order, every feature and the known number of cards to generate.
            values = [prefix, board, *(x[k][j] for k in ('seen','ours','first','friends','seq','extra')),
                      d.p.public[frame], d.c.points[frame,1:2]]
            key = tuple(np.asarray(v, dtype=np.int32).tobytes() for v in values)
            groups[key].append(lo+j)
    return list(groups.values())


def statistics(groups, mains, family, truth):
    stats = defaultdict(list)
    where = []
    for ids in groups:
        size = len(ids)
        if size < 2:
            continue
        where.extend(ids)
        total = np.count_nonzero(truth[ids], axis=1)
        assert total.min() == total.max() > 0
        cards = [Counter(v[v>0]) for v in truth[ids]]
        # One token for each threshold, so two Bolts vs one Bolt earns one.
        tokens = [[(c,k) for c,n in hand.items() for k in range(n)] for hand in cards]
        frequency = Counter(t for hand in tokens for t in hand)
        count = Counter(mains[ids])
        fam = Counter(family[ids])
        for i,hand in zip(ids,tokens,strict=True):
            stats['peers'].append(size-1)
            stats['distinct_mains'].append(len(count))
            stats['multiple_mains'].append(len(count)>1)
            stats['peer_hand'].append(sum(frequency[t]-1 for t in hand)/((size-1)*len(hand)))
            stats['peer_list'].append((count[mains[i]]-1)/(size-1))
            # Best *fixed* main in hindsight within each repeated observation.
            stats['modal_list'].append(max(count.values())/size)
            stats['peer_family'].append((fam[family[i]]-1)/(size-1) if family[i]>=0 else np.nan)
            stats['multiple_families'].append(len(set(fam)-{-1})>1)
    return np.array(where, dtype=np.int32), {k:np.asarray(v) for k,v in stats.items()}


def run():
    d, f, scores, audit = read()
    keys = equivalent_inputs(d,f)
    splits = split(d,f,audit)
    labels = d.labels['family'][d.game[f]]
    main = list_ids(d, f, 'all')[0]
    truth = Inputs.truth(d,f)
    rows = []
    for n in [2,5,10,25]:
        groups = [g for g in keys if len(g)>=n]
        ix, metrics = statistics(groups,main,labels,truth)
        for name in ['all','ever_none','ever_lands','ever_nonland','first_ever_none',
                     'first_ever_lands','first_ever_nonland','no_nonland','first']:
            mask = splits[name]
            ok = mask[ix]
            if ok.sum() < 10:
                continue
            # Compare within the same input, regardless of the output.
            subset = ix[ok]
            delta = scores['true']['matched'] - scores['current']['matched']
            rows.append(dict(group=name, min_repeats=n, total=int(mask.sum()), n=len(subset),
                             current=scores['current']['matched'][subset].mean(),
                             score_first=scores['score_first']['matched'][subset].mean(),
                             nearest_short=scores['nearest_short']['matched'][subset].mean(),
                             true=scores['true']['matched'][subset].mean(),
                             self_overlap=scores['current']['self_overlap'][subset].mean(),
                             share_total_gap=delta[subset].sum()/delta.sum(),
                             **{k:np.nanmean(v[ok]) for k,v in metrics.items()}))
    if rows:
        write(PUB/'ambiguity.csv',rows)
    distinct = len(keys)
    out = dict(groups=distinct, largest=max(map(len,keys)), repeated=sum(len(g)>1 for g in keys),
               covered=sum(len(g) for g in keys if len(g)>1), positions=len(f),
               code=digest(Path(__file__)), summary=digest(PUB/'summary.json'),
               csv=digest(PUB/'ambiguity.csv') if rows else None)
    save_json(PUB/'ambiguity.json',out)
    print('INPUTS', out)
    for r in rows:
        if r['min_repeats'] in (2,10) and r['group'] in ('all','first_ever_none','ever_lands','ever_nonland'):
            print(r['min_repeats'], r['group'], r['n'], 'of', r['total'],
                  {k:round(float(r[k]),5) for k in ('current','peer_hand','peer_list','modal_list',
                   'multiple_mains','multiple_families','share_total_gap')}, flush=True)


if __name__ == '__main__':
    run()
