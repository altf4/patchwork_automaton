"""The frozen-opponent curve uses the same held-out deals for both arms."""

import asyncio
from collections import Counter
from types import SimpleNamespace

from examples import evaluate_intermediate_rewards as evaluation
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.replay.native_ppo_experiment import INTERMEDIATE_PROTOCOL, digest_object, pin_json, read
from patchwork_automaton.rl.hartford_evaluation import sha256
from patchwork_automaton.rl.hartford_schedule import training_schedule


def test_fixed_parent_comparison_uses_only_reserved_games():
    reference = evaluation.reserved_schedule(42, 10, 'a' * 64, 'b' * 64)
    identities = {(r['seed'], r['index'], r['learner_deck'], r['opponent_deck'],
                   r['learner_seat'], r['starting_player']) for r in reference}
    for number in (25, 50):
        candidate = evaluation.reserved_schedule(42, number, 'c' * 64, 'b' * 64)
        assert identities == {(r['seed'], r['index'], r['learner_deck'], r['opponent_deck'],
                               r['learner_seat'], r['starting_player']) for r in candidate}
    seen_in_training = {r['seed'] for number in range(1, 51)
                        for r in training_schedule(HARTFORD_DECKS, round_id=number, seed=42)
                        if number <= 45 or r['partition'] == 'training'}
    assert not seen_in_training.intersection(r['seed'] for r in reference)
    assert Counter(r['learner_deck'] for r in reference) == {deck: 100 for deck in HARTFORD_DECKS}
    assert Counter(r['learner_deck'] for r in reference if r['starting_player'] == f"P{r['learner_seat']}"
                   ) == {deck: 50 for deck in HARTFORD_DECKS}


def test_resume_reads_completed_handoffs_and_reports_focal_seat_scores(tmp_path, monkeypatch):
    def fake_policy(directory, payload):
        directory.mkdir(parents=True)
        model = directory / 'policy.keras'
        model.write_bytes(payload)
        manifest = model.with_suffix('.manifest.json')
        manifest.write_text('{}')
        return {'policy.keras': sha256(model), 'policy.manifest.json': sha256(manifest)}

    focal = fake_policy(tmp_path / 'checkpoints/round-0010', b'focal')
    parent = fake_policy(tmp_path / 'control', b'parent')
    config = dict(protocol=INTERMEDIATE_PROTOCOL, intermediate_rewards='control', smoke=False, seed=42,
                  parent_sha256=parent['policy.keras'], parent_manifest_sha256=parent['policy.manifest.json'])
    pin_json(tmp_path / 'report.json', dict(checkpoints={'10': focal}))
    pin_json(tmp_path / 'manifest.json', dict(config=config, source={}, runtime={}))
    monkeypatch.setattr(evaluation, 'source_pins', lambda **kwargs: {})
    monkeypatch.setattr(evaluation, 'staged_environment', lambda args: None)
    monkeypatch.setattr(evaluation, 'runtime_receipt', lambda config: {})
    schedule = evaluation.reserved_schedule(42, 10, focal['policy.keras'], parent['policy.keras'])
    game = next(r for r in schedule if r['learner_seat'] == 1)
    monkeypatch.setattr(evaluation, 'reserved_schedule', lambda *args: [game])
    # The parent stopped before publishing its result. The learner occupied seat 1.
    row = dict(game, playback_pipeline='direct', status='loss', draw=False,
               learner_won=True, winner_seat=1, trajectories=[])
    output = tmp_path / 'frozen-opponent/round-0010'
    pin_json(output / 'handoffs' / f"game-{game['index']}.json", dict(row=row, sha256=digest_object(row)))
    args = SimpleNamespace(run=tmp_path, round=10, rustmage_root=tmp_path)
    asyncio.run(evaluation.evaluate(args))
    summary = read(output / 'summary.json')
    assert summary['overall']['wins'] == 1
    assert summary['by_learner_deck'][game['learner_deck']]['score'] == 1.
    assert summary['policy_sha256'] == focal['policy.keras']
    asyncio.run(evaluation.evaluate(args))
    assert read(output / 'summary.json') == summary
