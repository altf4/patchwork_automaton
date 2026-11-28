"""Test experimental controls without collecting training or opening held-out games."""
from collections import Counter
from itertools import product

import pytest

from examples import train_native_ppo as train
from patchwork_automaton.replay import decklist_experiment as study
from patchwork_automaton.replay.native_ppo_experiment import digest_object, planned, pin_json


def plan():
    return study.register_plan([31_000, 41_000, 51_000], 71_000, 2, 5, [2, 5])


def panel(protocol, phase, arm, number):
    return [row for version in protocol['frozen_opponent_versions']
            for row in study.eval_rows(protocol, phase, arm, number, 'x'*64, str(version).zfill(64),
                                       opponent_version=version)]


def test_decklists_and_deals_are_whole_and_disjoint():
    protocol = plan()
    pools = study.registrations()
    hashes = protocol['decklist_hashes']
    assert len({h for pool in hashes.values() for h in pool.values()}) == 22
    for phase in ('validation', 'test'):
        for key, cards in pools[phase].items():
            assert sum(cards.values()) == 60 and min(cards.values()) >= 1
            if key.endswith('-with'):
                other = pools[phase][key + 'out']
                assert sum((Counter(cards)-Counter(other)).values()) == 1
    a,b = (panel(protocol, 'test', mode, n) for mode,n in [('A',2),('B',5)])
    assert len(a) == protocol['test_games_per_run'] == len({r['index'] for r in a})
    base = {(r['seed'],r['learner_seat'],r['starting_player'],tuple(r['decks']))
            for r in a if r['opponent_version'] == 0}
    for v in (1025,1050,1075):
        group = [r for r in a if r['opponent_version'] == v]
        assert {(r['seed'],r['learner_seat'],r['starting_player'],tuple(r['decks'])) for r in group} == base
        assert {r['opponent_checkpoint_sha256'] for r in group} == {str(v).zfill(64)}
    assert not {r['seed'] for r in a} & {r['seed'] for r in study.eval_rows(protocol, 'validation','A',2,'x','y')}
    for first,second in zip(a,b,strict=True):
        seat = first['learner_seat']
        assert first['decklist_modes'][1-seat] == second['decklist_modes'][1-seat] == 'Control'
        assert first['decklist_modes'][seat] == 'A' and second['decklist_modes'][seat] == 'B'
        assert {k:v for k,v in first.items() if k not in ('decklist_modes','behavior_version')} == {
            k:v for k,v in second.items() if k not in ('decklist_modes','behavior_version')}
    for first, second in zip(a[::2],a[1::2],strict=True):
        assert (first['seed'],first['decks']) == (second['seed'],second['decks'])
        assert first['starting_player'] != second['starting_player']
        assert all(sum(card.quantity for card in d.cards)==60 for d in study.decks_for_game(first))


def test_matched_training_historical_and_scripted_inputs(tmp_path):
    cfg = dict(plan(), seed=31_000, warmup_games=0, visibility_mode='C')
    path = tmp_path / 'policy.keras'
    path.write_bytes(b'learner')
    historical = {str(v): dict(hashes={'policy.keras': str(v)*16}) for v in (1025,1050,1075)}
    cfg['schedule_sha256_by_round'] = {'2': digest_object(study.training_rows(cfg, 2))}
    rows = train.pin_opponents(planned(cfg, 2), path, historical)
    assert Counter(r['opponent_version'] for r in rows) == {1:580,1025:100,1050:100,1075:100,None:120}
    assert Counter(r['partition'] for r in rows) == {'training':800,'validation':200}
    for row in rows:
        assert row['decklist_modes'][row['learner_seat']] == 'C'
        expected = 'C' if row['opponent_version'] == 1 else 'Control'
        assert row['decklist_modes'][1-row['learner_seat']] == expected
        if row['opponent_version'] in (1025,1050,1075):
            assert row['opponent_checkpoint_sha256'] == historical[str(row['opponent_version'])]['hashes']['policy.keras']
    with pytest.raises(ValueError, match='disjoint'):
        study.register_plan([1,2,3], 400000, 2, 5, [5])


def test_selection_and_report_keep_complete_pairs_and_seed_variation(tmp_path):
    protocol = plan()
    rows = panel(protocol,'test','A',2)
    outcomes = {}
    for seed,arm in product(protocol['seeds'],study.ARMS):
        outcomes[seed,arm] = [dict(r,learner_won=(arm=='B' and seed!=51_000 and r['opponent_version'] in (0,1025)),adjudicated=False) for r in rows]
    outcomes[31_000,'A'][0]['adjudicated'] = True
    report = study.paired_report(protocol, outcomes, resamples=128)
    assert report['excluded_deals'] == 1 and report['included_deals'] == len(rows)//8 - 1
    diff = report['overall']['differences']['B minus A']
    assert diff['difference'] == pytest.approx(1/3)
    assert diff['ci95'][0] < diff['difference'] < diff['ci95'][1]
    assert set(report['by_opponent']) == {'v6-parent','identity-25','identity-50','identity-75'}
    for name in ('v6-parent','identity-25'):
        assert report['by_opponent'][name]['differences']['B minus A']['difference'] == pytest.approx(2/3)
    for name in ('identity-50','identity-75'):
        assert report['by_opponent'][name]['differences']['B minus A']['difference'] == 0
    assert len(report['by_seat']) == 2 and len(report['by_matchup']) == 36
    for _ in range(2):
        selection = study.select_checkpoint({2: outcomes[31_000,'A'], 5: outcomes[31_000,'B']})
        assert selection['round'] == 5 and selection['excluded_deals'] == 1
        pin_json(tmp_path / 'selected.json', selection)
    with pytest.raises(ValueError, match='Incomplete'):
        study.select_checkpoint({2: outcomes[31_000,'A'][1:]})
