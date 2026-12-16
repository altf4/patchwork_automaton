"""Decode complete inventory samples only after every list has been selected."""
import time
from pathlib import Path

import numpy as np

from choose import checked_inputs
from controls import PUB, PRIVATE, setup
from proposals import ARMS
from patchwork_automaton.belief.recognition.hands import STATS
from patchwork_automaton.belief.recognition.report import list_ids
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.shared.hands import sample_score
from patchwork_automaton.belief.shared.reference import decoder
from patchwork_automaton.belief.studies.core import Inputs


def support(bank, ids, shown, truth):
    """After selection, how much of the true hand could this inventory hold?"""
    total = (truth > 0).sum(1)
    hits = np.zeros(ids.shape, np.int32)
    for j in range(int(total.max())):
        name = truth[:, j]
        seen = (shown == name[:, None]).sum(axis=1)
        k = (truth[:, :j+1] == name[:, None]).sum(axis=1)
        hits += (name[:, None] > 0) & (bank.cat.copies[name[:, None], ids] >= (seen+k)[:, None])
    return (hits / total[:, None]).mean(1), (hits == total[:, None]).mean(1)


def run():
    t = time.monotonic()
    base = checked_inputs()
    record = read_json(PUB / 'choices.json')
    assert record['controls'] == digest(PUB / 'controls.json')
    assert all(digest(file) == sha for file, sha in record['code'].items())
    assert digest(PRIVATE / 'choices.npz') == record['choices']
    d, f, engine, _, u = setup()
    with np.load(PRIVATE / 'choices.npz') as a:
        c = {k: a[k] for k in a.files}
    with np.load(PRIVATE / 'predictions.npz') as a:
        z, shown = a['z'], a['public']
    with np.load(PRIVATE / 'controls.npz') as a:
        values = {k: a[k] for k in a.files}
    _, known, unique = list_ids(d, f, 'all')
    assert unique == base['catalogue']
    np.testing.assert_array_equal(known, c['audit_direct_min_miss'] == 0)
    true_hand = Inputs.truth(d, f)
    model = decoder(engine.net, engine.bank.cat)
    for arm in ARMS:
        if arm != 'true':
            ix = c['id_' + arm]
            possible, whole = support(engine.bank, ix, shown, true_hand)
            if arm != 'current':
                stats = sample_score(d, f, model, z, u, ix)
                values.update({arm + '_' + key: val for key, val in stats.items()})
        else:
            possible = whole = np.ones(len(f))
        values[arm + '_support'] = possible
        values[arm + '_whole_support'] = whole
        hit, brier = values[arm+'_matched'], values[arm+'_count_score']
        if (hit > possible + 1e-10).any() or (values[arm+'_exact'] > whole + 1e-10).any():
            raise ValueError('Recovered impossible hand')
        print(arm, 'matched', round(hit.mean(),7), 'Brier', round(brier.mean(),7),
              'hand support', round(possible.mean(),7), 'elapsed', round(time.monotonic()-t,1),
              flush=True)
    checks = {}
    for a,b,mask in [
        ('current','score_first', c['audit_compressed']==0),
        ('current','direct', c['audit_compressed']==0),
        ('nearest_short','nearest_all', c['id_nearest_short'][:,0]==c['id_nearest_all'][:,0]),
        ('nearest_all','true',known),
        ('nearest_short','true',c['audit_current_min_miss']==0),
    ]:
        errors = {}
        for key in (*STATS,'support','whole_support'):
            x = values[a+'_'+key][mask]
            y = values[b+'_'+key][mask]
            errors[key] = float(np.max(np.abs(x-y)))
            np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)
        checks[a+'_vs_'+b] = dict(n=int(mask.sum()), max_errors=errors)
    assert all(np.isfinite(arr).all() for arr in values.values())
    np.savez(PRIVATE / 'scores.npz', **values)
    save_json(PUB / 'score.json', dict(
        code=digest(Path(__file__)), choices=digest(PUB / 'choices.json'),
        scores=digest(PRIVATE / 'scores.npz'), arms=list(ARMS), positions=len(f),
        draws=int(u.shape[1]), primary_worlds=5*int(u.shape[0]*u.shape[1]),
        sensitivity_worlds=int(u.shape[0]*u.shape[1]), identical_input_checks=checks,
        known=int(known.sum()), unknown=int((~known).sum()), seconds=time.monotonic()-t))
    print('Verified equal-input comparisons,', round(time.monotonic()-t,1), 'seconds', flush=True)


if __name__ == '__main__':
    run()
