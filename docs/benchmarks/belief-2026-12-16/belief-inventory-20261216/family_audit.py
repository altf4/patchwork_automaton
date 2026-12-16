"""Audit exact family probabilities, tie counts and independent inventory distances."""
import time
from pathlib import Path
import numpy as np

from choose import checked_inputs
from controls import PUB, PRIVATE, setup
from proposals import PUBLIC, forecast
from summary import split
from patchwork_automaton.belief.recognition.report import write
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.studies.scoring import paired


def run():
    start = time.monotonic()
    checked_inputs()
    d, f, engine, _, u = setup()
    bank = engine.bank
    assert read_json(PUB/'choices.json')['choices'] == digest(PRIVATE/'choices.npz')
    with np.load(PRIVATE/'predictions.npz') as inp, np.load(PRIVATE/'choices.npz') as stored:
        x = {k:inp[k] for k in ('extra','public','weights','coins')}
        choices = {k:stored[k] for k in stored.files}
    audit = {k[6:]:arr for k,arr in choices.items() if k.startswith('audit_')}
    groups = split(d,f,audit)
    groups = {k:groups[k] for k in ['all','ever_none','ever_lands','ever_nonland','no_nonland',
                                   'first','first_ever_none','first_ever_lands','first_ever_nonland',
                                   'with_game1','known','new','compressed','uncompressed']}
    delta = np.load(PRIVATE/'delta.npy',mmap_mode='r')
    odds = np.load(PRIVATE/'odds.npy',mmap_mode='r')
    y = engine.space.target(d)[d.game[f]]
    true = d.c.decks_dense[d.game[f]]
    matches = d.g[d.game[f],1]
    results = {k:[] for k in PUBLIC}
    nchecks = 0
    for i in range(len(f)):
        pred = forecast(bank,x['extra'][i],x['public'][i],x['weights'][i],
                        delta[i],odds[i],x['coins'][i])
        # Independently verify the two maxima using bank card counts instead
        # of inventory threshold features, and validate posterior tie breaks.
        ids = pred.ids
        loss = np.zeros(len(ids),np.int32)
        for name, copies in true[i]:
            if copies:
                loss += np.maximum(0, int(copies)-bank.cat.copies[name,ids].astype(np.int32))
        nchecks += len(ids)
        for arm in PUBLIC:
            assert np.array_equal(pred.draws[arm],choices['id_'+arm][i])
            ix,p = pred.laws[arm]
            missing = loss[ix]
            best = ix[missing==missing.min()]
            assert len(best)==audit[arm+'_ties'][i]
            assert missing.min()==audit[arm+'_min_miss'][i]
            if arm in ('current','direct'):
                name = 'nearest_short' if arm=='current' else 'nearest_all'
                choice = choices['id_'+name][i,0]
                assert ids[best[np.argmax(pred.laws['direct'][1][best])]]==choice
            # Keep the small unlabelled probability in a separate bin. Do not
            # renormalize a forecast after filtering the evaluation labels.
            prob = np.bincount(bank.tags[ids[ix]]+1,weights=p,minlength=len(engine.space.labels)+1)
            assert abs(1.-prob.sum())<1e-10
            top = prob.argmax()
            match = prob[y[i]+1]
            if y[i]>=0:
                assert abs(choices[arm+'_tag_mass'][i]-match)<1e-10
            results[arm].append((prob[top],float(top==y[i]+1),match,prob@prob,1.-2.*match+prob@prob))
        if (i+1)%3000==0:
            print('Rechecked',nchecks,'candidate distances',flush=True)
    rows = []
    for arm in PUBLIC:
        confidence,correct,observed,concentration,brier = np.array(results[arm]).T
        for group,mask in groups.items():
            selected = mask & (y>=0)
            bins = [('all',np.ones(len(f),bool))]
            edges = np.array([.1,.25,.5,.75,.9,.99])
            degree = np.searchsorted(edges,confidence,side='right')
            bins += [(str(j),degree==j) for j in range(len(edges)+1)]
            for label,which in bins:
                ok = selected & which
                if ok.sum()<10:
                    continue
                rows.append(dict(arm=arm,group=group,bin=label,n=int(ok.sum()),
                    confidence=confidence[ok].mean(),correct=correct[ok].mean(),
                    observed_mass=observed[ok].mean(),concentration=concentration[ok].mean(),
                    brier=brier[ok].mean(),**paired(correct[ok]-confidence[ok],matches[ok])))
                if label=='all' and arm=='current':
                    print(group, int(ok.sum()),'top prob, top accuracy, expected and actual match',
                          *(round(float(v[ok].mean()),5) for v in
                            (confidence,correct,concentration,observed)),flush=True)
    write(PUB/'family_confidence.csv',rows)
    assert nchecks==read_json(PUB/'choices.json')['scored']
    save_json(PUB/'family_audit.json',dict(
        labelled=int((y>=0).sum()), thresholds=edges.tolist(), seconds=time.monotonic()-start,
        positions=len(f), verified_distances=nchecks, draws_per_arm=int(u.shape[0]*u.shape[1]),
        verified_ties=True, verified_public_choices=list(PUBLIC),
        csv=digest(PUB/'family_confidence.csv'),summary=digest(PUB/'summary.json'),
        code=digest(Path(__file__))))


if __name__=='__main__':
    run()
