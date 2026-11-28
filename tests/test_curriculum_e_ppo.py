import json
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_curriculum_e_ppo as rl


def test_universal_recipe_only_changes_initializer():
    old = dict(parent='archived', parent_sha256='archived', intermediate_rewards='universal',
               protocol=rl.PROTOCOL, seed=832627000000, workers=32)
    config = dict(old, parent='selected', parent_sha256='selected')
    schedule = {'schedule_sha256': rl.SCHEDULE}
    rl.check_recipe(config, old, schedule, {}, {}, 'selected')
    for changed, deals, runtime in [(dict(config, intermediate_rewards='family'), schedule, {}),
                                    (dict(config, workers=16), schedule, {}),
                                    (config, {'schedule_sha256':'other'}, {}),
                                    (config, schedule, {'schema':'other'})]:
        with pytest.raises(ValueError, match='differs'):
            rl.check_recipe(changed, old, deals, runtime, {}, 'selected')


def test_official_evaluator_binds_control_independently(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    archive = next((p / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz'
                    for p in [repo,*repo.parents]
                    if (p / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz').exists()),None)
    if not archive:
        pytest.skip('Requires archived Experiment E release')
    src = tmp_path / 'examples/evaluate_intermediate_rewards.py'
    src.parent.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        src.write_bytes(tar.extractfile('examples/evaluate_intermediate_rewards.py').read())
    out = tmp_path/'fixed_evaluator.py'
    rl.fixed_evaluator(tmp_path,out,Path('/frozen/Control/policy.keras'),'selected')
    text = out.read_text()
    assert "parent = Path('/frozen/Control/policy.keras')" in text
    assert "config['parent_sha256'] != 'selected'" in text
    assert f"opponent_checkpoint_sha256='{rl.CONTROL}'" in text
    assert f"opponent_sha256='{rl.CONTROL}'" in text
    assert "opponent_name='Control'" in text
    src.write_text(text)
    with pytest.raises(ValueError, match='source'):
        rl.fixed_evaluator(tmp_path,out,Path('/frozen/Control/policy.keras'),'selected')


def test_natural_scores_count_censored_games_and_bootstrap_whole_blocks():
    rows = [dict(block_id=block, decks=['focal','other'], status='win' if block else 'loss',
                 learner_won=bool(block), draw=False) for block in (0,1) for _ in range(4)]
    # All seats in a deal have the same result. Resampling individual games
    # would incorrectly narrow the confidence interval to inside [0,1].
    panel = rl.direct_score(rows,'weighted')
    assert panel['natural_score_ci95'] == [0.,1.] and panel['natural_score'] == .5
    rows[-1] = dict(rows[-1],status='draw',draw=True,learner_won=False,
                    adjudicated=True,reason='decision_limit')
    panel = rl.direct_score(rows,'hartford')
    assert (panel['scheduled'],panel['natural'],panel['wins'],panel['losses'],panel['draws']) == (8,7,3,4,0)
    assert panel['incomplete_reasons'] == {'decision_limit':1} and panel['adjudicated'] == 1
    assert panel['natural_score'] == 3/7
    assert rl.direct_score([], 'weighted')['natural_win_rate'] is None


def test_completion_requires_universal_checkpoints_and_selected_initializer(tmp_path, monkeypatch):
    import hashlib
    def dump(path, value):
        path.write_text(json.dumps(value))
    root = tmp_path/'checkpoints/round-0050'
    root.mkdir(parents=True)
    names = ('policy.keras','policy.manifest.json','state.json','optimizer.npz','critic-optimizer.npz')
    expected = {}
    for name in names:
        (root/name).write_bytes(name.encode())
        expected[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(rl,'MANIFEST',expected['policy.manifest.json'])
    dump(tmp_path/'report.json',{'checkpoints':{'50':expected}})
    assert not rl.committed(tmp_path,50,'selected')
    receipt = dict(success=True,reload_exact=True,parent_sha256='selected',endpoint=expected,
                   protocol=rl.PROTOCOL,intermediate_rewards='universal',completed_rounds=50,
                   completed_games=49000,reserved_endpoint_games=1000)
    dump(tmp_path/'completion.json',receipt)
    assert rl.committed(tmp_path,50,'selected')
    for edit in [dict(intermediate_rewards='family'),dict(parent_sha256=rl.CONTROL)]:
        dump(tmp_path/'completion.json', dict(receipt,**edit))
        with pytest.raises(ValueError,match='completion'):
            rl.committed(tmp_path,50,'selected')
