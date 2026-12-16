"""Run frozen public proposals, then compare them with inventory-only selections."""
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from controls import PUB, PRIVATE, setup
from proposals import ARMS, forecast, diagnose
from patchwork_automaton.belief.recognition.space import unpack
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.shared.hands import sampled_list_score


def checked_inputs():
    base = read_json(PUB / 'controls.json')
    assert base['code'] == digest('controls.py') and base['protocol'] == digest('protocol.md')
    for key, sha in base['files'].items():
        assert sha == digest(PRIVATE / key), key
    return base


def run():
    t = time.monotonic()
    base = checked_inputs()
    d, f, engine, corrections, u = setup()
    bank = engine.bank
    assert base['signature'] == engine.signature
    with np.load(PRIVATE / 'predictions.npz') as data:
        inp = {k: data[k] for k in data.files}
    np.testing.assert_array_equal(inp['coins'], u[:, :, 0])
    np.testing.assert_array_equal(inp['public'], d.p.public[f])
    delta = np.load(PRIVATE / 'delta.npy', mmap_mode='r')
    odds = np.load(PRIVATE / 'odds.npy', mmap_mode='r')
    # Targets are kept separate. The only privileged input for choosing a list
    # is the active inventory. The label is used only to score the hypotheses.
    true = d.c.decks_dense[d.game[f]]
    targets = engine.space.index(unpack(true))
    family = engine.space.target(d)[d.game[f]]
    np.testing.assert_array_equal(true[:, :, 1].sum(1), inp['extra'][:, 0])
    accum = defaultdict(list)
    tfull = 0.
    count = 0
    for j in range(len(f)):
        at = time.perf_counter()
        pred = forecast(bank, inp['extra'][j], inp['public'][j], inp['weights'][j],
                        delta[j], odds[j], inp['coins'][j])
        tfull += time.perf_counter() - at
        if not np.array_equal(pred.draws['current'], inp['base'][j]):
            raise ValueError(f'Baseline disagrees with original at {j}')
        for name, pick in pred.draws.items():
            accum['id_' + name].append(pick)
        choice, audit, metrics = diagnose(bank, pred, targets[j], family[j])
        for name, pick in choice.items():
            accum['id_' + name].append(np.full(u.shape[1], pick, np.int32))
        if not audit['compressed']:
            assert choice['nearest_short'] == choice['nearest_all']
            for key in ('score_first', 'direct'):
                assert np.array_equal(pred.draws['current'], pred.draws[key])
        for key, value in audit.items():
            accum['audit_' + key].append(value)
        for key, row in metrics.items():
            for item, val in row.items():
                accum[key + '_' + item].append(val)
        count += len(pred.ids)
        if (j + 1) % 1000 == 0 or j == 0:
            print('Positions', j+1, 'candidate scores', count, 'elapsed', round(time.monotonic()-t,1),
                  flush=True)
    result = {k: np.asarray(v, dtype=np.int32 if k.startswith('id_') else float)
              for k,v in accum.items()}
    # Independent cross-check using physical counts, without threshold encoding.
    for arm in ARMS:
        if arm == 'true':
            continue
        score = sampled_list_score(d, f, bank, result['id_' + arm])
        result[arm + '_draw_inventory'], result[arm + '_draw_exact_list'] = score.T
        if arm.startswith('nearest'):
            for key in ('inventory', 'exact_list'):
                np.testing.assert_allclose(result[arm + '_' + key], result[arm + '_draw_' + key],
                                           rtol=0, atol=1e-12)
        print(arm, 'expected inventory', round(result[arm+'_inventory'].mean(),6),
              'exact', round(result[arm+'_exact_list'].mean(),6), flush=True)
    result['true_draw_inventory'] = result['true_draw_exact_list'] = np.ones(len(f))
    np.savez(PRIVATE / 'choices.npz', **result)
    save_json(PUB / 'choices.json', dict(
        code={k: digest(k) for k in ['choose.py','proposals.py']},
        controls=digest(PUB / 'controls.json'), arms=list(ARMS), rows=len(f), scored=count,
        old_choices_reproduced=int(inp['base'].size), validated_physical_inventory=True,
        compressed=int(result['audit_compressed'].sum()),
        unobserved_thresholds=int((true[:, :, 1].sum(1)-(targets >= 0).sum(1)).sum()),
        choices=digest(PRIVATE / 'choices.npz'), proposal_seconds=tfull,
        seconds=time.monotonic()-t))
    print('Saved', count, 'candidate scores evaluated,', round(time.monotonic()-t,1), 's', flush=True)


if __name__ == '__main__':
    run()
