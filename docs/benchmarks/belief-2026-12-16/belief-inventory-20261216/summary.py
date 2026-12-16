"""Matched analyses on Raytracer. Publish aggregates only."""
import os
from pathlib import Path
import numpy as np

from controls import PRIVATE, PUB
from proposals import ARMS, PUBLIC
from patchwork_automaton.belief.recognition.data import Dataset
from patchwork_automaton.belief.recognition.family_check import groupby
from patchwork_automaton.belief.recognition.hands import STATS
from patchwork_automaton.belief.recognition.report import write, list_ids
from patchwork_automaton.belief.recognition.worlds import panel
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.shared.robustness import contributor_groups
from patchwork_automaton.belief.studies.scoring import paired

PAIRS = [('score_first','current'), ('direct','current'), ('direct','score_first'),
         ('nearest_short','current'), ('nearest_all','nearest_short'), ('true','nearest_all'),
         ('true','current'), ('true','nearest_short')]
METRICS = ('matched','count_score','inventory','exact_list','support','role_brier')
HANDS = (*STATS, 'support','whole_support','self_overlap','self_minus_observed')
DECKS = ('inventory','miss','exact_list','within4','tag_mass','draw_inventory','draw_exact_list')


def read():
    receipt = read_json(PUB / 'score.json')
    assert receipt['choices'] == digest(PUB / 'choices.json')
    assert digest(PRIVATE / 'scores.npz') == receipt['scores']
    assert digest(PRIVATE / 'choices.npz') == read_json(PUB / 'choices.json')['choices']
    d = Dataset(Path(os.environ['O']) / 'features')
    root, f = panel(d, 2)
    ref = read_json(PUB / 'controls.json')
    assert ref['signature']['data'] == d.hash and ref['frames'] == digest(root/'frames.npy')
    scores, audit = {name:{} for name in ARMS}, {}
    with np.load(PRIVATE / 'scores.npz') as raw, np.load(PRIVATE / 'choices.npz') as meta:
        for arm in ARMS:
            s = scores[arm]
            for key in (*STATS, 'support','whole_support'):
                s[key] = raw[arm+'_'+key]
            # Unbiased average overlap of two distinct worlds on a position.
            # Under calibrated iid forecasts its expectation equals matched.
            k = ref['draws']
            s['self_overlap'] = (k * (1. - s['diversity']) - 1.) / (k - 1.)
            s['self_minus_observed'] = s['self_overlap'] - s['matched']
            for key in DECKS:
                s[key] = meta[arm+'_'+key]
        for key in meta.files:
            if key.startswith('audit_'):
                audit[key[6:]] = meta[key]
    return d, f, scores, audit


def split(d, f, a):
    groups = {}
    for group, turn, mask in groupby(d, f):
        if turn == 'all':
            groups[group] = mask
        elif group == 'by_turn':
            groups['turn_' + turn] = mask
        elif group == 'all':
            groups['turns_' + turn] = mask
    miss, full = a['current_min_miss'], a['direct_min_miss']
    assert np.array_equal(groups['new'], full > 0)
    assert (groups['ever_none'] + 1 * groups['ever_lands'] + groups['ever_nonland'] == 1).all()
    groups.update(
        compressed=a['compressed'] > 0, uncompressed=a['compressed'] == 0,
        known=full == 0, exact_short=miss == 0, exact_omitted=(miss>0) & (full==0),
        neither=full>0, no_nonland=~groups['ever_nonland'],
        lossless=miss==full, coverage_loss=miss>full,
        later_no_history=groups['later'] & ~groups['with_game1'],
        short_1_4=(miss>0) & (miss<=4), short_5_12=(miss>4) & (miss<=12),
        short_13plus=miss>12, full_1_4=(full>0) & (full<=4),
        full_5_12=(full>4) & (full<=12), full_13plus=full>12,
    )
    for key in ['ever_none','ever_lands','ever_nonland']:
        for part in ['known','new','exact_short','exact_omitted','compressed','with_game1','later_no_history']:
            groups[part+'_' + key] = groups[part] & groups[key]
    return {g:m for g,m in groups.items() if m.sum() >= 10}


def mean(x):
    finite = np.isfinite(x)
    return float(x[finite].mean()) if finite.any() else None


def run():
    d, f, scores, audit = read()
    groups = split(d, f, audit)
    match = d.g[d.game[f],1]
    main = list_ids(d, f, 'all')[0]
    source = contributor_groups(d)[d.game[f]]
    units = dict(match=match, main=main, contributor=source)
    rows, differences, coverage, sensitivity = [], [], [], []
    for group, mask in groups.items():
        info = dict(group=group, n=int(mask.sum()))
        for arm in ARMS:
            s = scores[arm]
            metrics = {key: mean(s[key][mask]) for key in (*HANDS,*DECKS)}
            for key in ('matched','count_score','self_minus_observed'):
                ci = paired(s[key][mask], match[mask])
                metrics.update({key+'_'+k:ci[k] for k in ('low','high')})
            rows.append(dict(**info, arm=arm, **metrics))
        cov = {key:mean(v[mask]) for key,v in audit.items()}
        for x in PUBLIC:
            miss = audit[x+'_min_miss'][mask]
            tags = audit[x+'_family_present'][mask]
            cov[x+'_exact_present'] = int((miss == 0).sum())
            cov[x+'_within4_present'] = int((miss <= 4).sum())
            cov[x+'_family_n'] = int(np.isfinite(tags).sum())
            cov[x+'_median_candidates'] = float(np.median(audit[x+'_candidates'][mask]))
            cov[x+'_tied'] = int((audit[x+'_ties'][mask] > 1).sum())
        coverage.append(dict(**info, **cov))
        for a,b in PAIRS:
            for key in METRICS:
                x, y = scores[a][key][mask], scores[b][key][mask]
                change = x-y
                item = dict(**info, arm=a, reference=b, metric=key)
                differences.append(dict(**item, **paired(change,match[mask])))
                if key not in ('matched','count_score') or group not in (
                    'all','ever_none','ever_lands','ever_nonland','compressed','known','new'):
                    continue
                for name,unit in units.items():
                    ix = np.unique(unit[mask], return_inverse=True)[1]
                    freq = np.bincount(ix)
                    eq = float((np.bincount(ix,weights=change)/freq).mean())
                    sensitivity.append(dict(**item, unit=name, equal=eq,
                                            **paired(change,ix,indexed=True)))
    for name, items in [('scores', rows), ('paired', differences), ('coverage',coverage),
                        ('sensitivity',sensitivity)]:
        write(PUB / (name + '.csv'), items)
    for group in ('all','ever_none','ever_lands','ever_nonland','compressed','known','new',
                  'exact_short','exact_omitted','first','with_game1','later_no_history'):
        subset = [v for v in rows if v['group']==group]
        print(group,subset[0]['n'],*[round(100*r['matched'],4) for r in subset],flush=True)
    for item in differences:
        if item['group']=='all' and item['metric'] in ('matched','count_score'):
            print(item['arm'],item['reference'],item['metric'],
                  *(round(item[k],7) for k in ('delta','low','high')),flush=True)
    save_json(PUB/'summary.json',dict(
        code=digest(Path(__file__)), score=digest(PUB/'score.json'), groups=len(groups),
        units={k:len(np.unique(v)) for k,v in units.items()},
        csv={k.name:digest(k) for k in sorted(PUB.glob('*.csv')) if k.stem in
             ('scores','paired','coverage','sensitivity')}))


if __name__ == '__main__':
    run()
