"""The curriculum enters PPO only with a fresh gate and the original paired D deals."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import curriculum_d_coverage as cov
import run_curriculum_d_ppo as rl


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_native_coverage_resumes_and_requires_new_policy(tmp_path):
    parent_sha = 'f'*64
    variants = {'a4802add16c31eed': dict(rule_demonstrated=False, missing_profile_rule=False,
                failed_noop=0, components=['reanimate'], required_any_of=['reanimate'])}
    calls = []

    def execute(cmd, *, gpu):
        assert not gpu
        path = Path(cmd[2])
        if path.name == 'report_experiment_d_coverage.py':
            supplements = len([v for v in cmd if v in ('--supplement', '--guided')])
            dest = cmd[cmd.index('--out') + 1]
            passed = supplements == 3
            dump(dest / 'coverage.json', dict(pins=dict(policy_sha256=parent_sha),
                 totals=dict(primary_games=4988, rule_demonstrated_families=508 if passed else 507,
                             rule_demonstrated_variants=4987 if passed else 4986),
                 all_rules_demonstrated=passed, variants=variants))
            return
        calls.append(path.name)
        assert cmd[cmd.index('--policy') + 1] == tmp_path / 'selected.keras'
        out = cmd[cmd.index('--output') + 1]
        if '--deals' in cmd:
            assert cov.read(cmd[cmd.index('--deals') + 1]) == cov.EXPLICIT_DEALS
        dump(out / 'report.json', dict(status='complete'))

    args = (tmp_path, tmp_path, tmp_path / 'selected.keras', parent_sha, tmp_path/'catalog', execute, lambda *a, **k: None)
    assert cov.collect_coverage(*args).parent.name == 'report-003'
    assert calls == ['experiment_d_diagnostic.py', 'experiment_d_diagnostic_targeted.py',
                     'experiment_d_diagnostic_targeted.py', 'experiment_d_diagnostic_guided.py']
    calls.clear()
    assert cov.collect_coverage(*args).exists()
    assert not calls
    with pytest.raises(ValueError, match='different policy'):
        cov.collect_coverage(*[*args[:3], '0'*64, *args[4:]])


def test_missing_rule_or_false_reward_has_no_guided_shortcut():
    for attr in ('failed_noop', 'guided_failed_noop', 'missing_profile_rule'):
        entry = dict(rule_demonstrated=False, missing_profile_rule=False, failed_noop=0,
                     components=['pressure'], required_any_of=['pressure'])
        entry[attr] = True
        with pytest.raises(ValueError, match='missing rule or invalid no-op'):
            cov.remaining_requests(dict(variants={'test': entry}))


def test_input_changes_abort_resume(tmp_path):
    path = tmp_path/'selection.json'
    cov.pin(path, dict(checkpoint='a'))
    cov.pin(path, dict(checkpoint='a'))
    with pytest.raises(ValueError, match='Resume data changed'):
        cov.pin(path, dict(checkpoint='b'))


def test_evaluation_adapter_preserves_frozen_opponent_and_checks_selected_parent(tmp_path):
    template = """from pathlib import Path
def evaluate(args):
    config = {'parent_sha256': 'selected'}
    parent = args.run / 'control' / 'policy.keras'
    return parent, config['parent_sha256'], config['parent_manifest_sha256']
"""
    src = tmp_path / 'examples/evaluate_intermediate_rewards.py'
    src.parent.mkdir()
    src.write_text(template)
    evaluator = tmp_path/'evaluate.py'
    rl.fixed_evaluator(tmp_path, evaluator, Path('/archive/november/policy.keras'), 'selected', cov.sha(src))
    contents = evaluator.read_text()
    assert rl.IMITATION in contents and rl.MANIFEST in contents
    namespace = {'sha256': lambda _: 'selected'}
    exec(compile(contents, str(evaluator), 'exec'), namespace)
    from types import SimpleNamespace
    assert namespace['evaluate'](SimpleNamespace(run=tmp_path)) == (Path('/archive/november/policy.keras'),
                                                                   rl.IMITATION, rl.MANIFEST)
    namespace['sha256'] = lambda _: 'impostor'
    with pytest.raises(ValueError, match='initializer'):
        namespace['evaluate'](SimpleNamespace(run=tmp_path))


def test_committed_milestone_checks_files_and_last_receipt(tmp_path):
    root = tmp_path/'checkpoints/round-0050'
    root.mkdir(parents=True)
    policy = root/'policy.keras'
    policy.write_bytes(b'checkpoint')
    expected = {'policy.keras': cov.sha(policy)}
    dump(tmp_path/'report.json', {'checkpoints': {'50': expected}})
    assert not rl.committed(tmp_path, 50, 'selected')
    dump(tmp_path/'completion.json', dict(success=True, reload_exact=True, parent_sha256='selected',
        endpoint=expected, intermediate_rewards='family', completed_rounds=50, completed_games=49000,
        reserved_endpoint_games=1000))
    assert rl.committed(tmp_path, 50, 'selected')
    policy.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='no longer matches'):
        rl.committed(tmp_path, 50, 'selected')


def test_natural_paired_scores_exclude_one_sided_cutoffs():
    import numpy as np
    common = dict(learner_seat=0, starting_player='P0')
    win = dict(common, status='win', learner_won=True, draw=False)
    loss = dict(common, status='loss', learner_won=False, draw=False)
    draw = dict(common, status='draw', learner_won=False, draw=True)
    limit = dict(draw, adjudicated=True, reason='turn_limit')
    result = rl.panel([(loss, win), (draw, draw), (limit, win), (loss, limit)], np.random.default_rng(38))
    assert result['scheduled_pairs'] == 4 and result['either_incomplete'] == 2
    assert result['historical']['reasons'] == {'turn_limit': 1} and result['curriculum']['incomplete'] == 1
    natural = result['both_finished_naturally']
    assert natural['pairs'] == 2 and natural['estimate'] == .5
    assert natural['outcomes'][0] == {'wins': 0, 'draws': 1, 'losses': 1}
    assert result['historical_protocol_including_adjudicated_draws']['pairs'] == 4
    assert rl.panel([(limit, win)], np.random.default_rng(38))['both_finished_naturally']['estimate'] is None


def test_paired_historical_panel_matches_combo_learner_not_opponent(monkeypatch):
    values = {}
    for name, policy in (('old','historical-policy'), ('new','selected-policy')):
        root = Path(name)
        eval_dir = root/'frozen-opponent/round-0050'
        values[root/'report.json'] = {'checkpoints': {'50': {'policy.keras': policy}}}
        schedule = []
        for i in range(1000):
            learner = 'Combo / A' if i < 172 else 'Control / B'
            opponent = 'Combo / C' if i >= 172 else 'Aggro / D'
            seat = i % 2
            pair = [opponent, learner] if seat else [learner, opponent]
            row = dict(index=i, seed=5000+i, learner_seat=seat, decks=pair, deck_variants=['v0','v1'],
                       starting_player=f'P{i//2%2}', learner_deck=learner, opponent_deck=opponent,
                       deck_manifest_sha256='catalog', learner_checkpoint_sha256=policy,
                       opponent_checkpoint_sha256=rl.IMITATION, behavior_version=50)
            schedule.append(row)
            won = i < 172 and name=='new'
            winner = seat if won else 1-seat
            values[eval_dir/'results'/f'game-{i:06d}.json'] = dict(row, status='win' if winner==0 else 'loss',
                        learner_won=won, winner_seat=winner, draw=False, trajectories=[])
        values[eval_dir/'schedule.json'] = schedule
        values[eval_dir/'summary.json'] = dict(overall=dict(games=1000, score=.172 if name=='new' else 0.),
                            policy_sha256=policy, opponent_checkpoint_sha256=rl.IMITATION)
    monkeypatch.setattr(rl, 'read', values.__getitem__)
    result = rl.paired_results(Path('new'), Path('old'), 50)
    assert result['combo_learner']['scheduled_pairs'] == 172
    assert result['combo_learner']['both_finished_naturally']['estimate'] == 1.
    assert result['overall']['both_finished_naturally']['estimate'] == .172
    wrong = values[Path('new/frozen-opponent/round-0050/schedule.json')][0]
    wrong['deck_variants'] = ['v7','v5']
    values[Path('new/frozen-opponent/round-0050/results/game-000000.json')]['deck_variants'] = wrong['deck_variants']
    with pytest.raises(ValueError, match='reserved deals differ'):
        rl.paired_results(Path('new'), Path('old'), 50)
