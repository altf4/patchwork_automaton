import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchwork_automaton.replay import tactical_stage
from patchwork_automaton.replay.tactical_cutoff import cutoff_training_counts


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def cutoff(tmp_path):
    full = tmp_path/'data/full'
    counts = {'one': 2, 'two': 3}
    recipe = dict(families=2, seed=43, holdout_card_seed=3, training_per_routine=3,
                  validation_per_routine=1, test_per_routine=1)
    write(tmp_path/'protocol.json', recipe)
    seal = write(full.parent/'cutoff.json', dict(format='tactical-curriculum-cutoff-v1',
                 protocol_sha256='generator', highest_record_id=9, training_by_family=counts,
                 validation_per_family=1, test_per_family=1))
    coverage_sha = write(full/'coverage.json', dict(independent_parents_by_family_partition={
        f'{f}/{p}': n if p == 'training' else 1 for f,n in counts.items() for p in ('training','validation','test')}))
    manifest = full/'manifest.json'
    source_sha = write(manifest, dict(card_identity_holdout={'seed':3}, seed=43,
        production=dict(protocol_sha256='generator', cutoff_sha256=seal, stage='full'),
        records=9, independent_parents=9, coverage_sha256=coverage_sha,
        challenge=dict(families=list(counts), purpose='coverage', training_by_family=counts,
                       quotas=dict(training=3, validation=1, test=1))))
    return recipe, manifest, source_sha, counts, seal


def test_coordinator_admits_only_explicit_cutoff_and_keeps_original_goal(tmp_path, monkeypatch, cutoff):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    from run_control_curriculum_10x import admit_source
    recipe, manifest, sha, counts, seal = cutoff
    original = (tmp_path/'protocol.json').read_bytes()
    with pytest.raises(ValueError, match='requires --finalize-at-cutoff'):
        admit_source(tmp_path, recipe, False)
    assert admit_source(tmp_path, recipe, True) == (counts, seal)
    assert admit_source(tmp_path, recipe, True) == (counts, seal)
    assert (tmp_path/'protocol.json').read_bytes() == original
    amendment = json.loads((tmp_path/'generation-cutoff.json').read_text())
    assert amendment['training_parents'] == 5
    assert amendment['source_manifest_sha256'] == sha
    assert amendment['original_training_target'] == 6
    with pytest.raises(ValueError, match='manifest differs'):
        cutoff_training_counts(manifest, counts, 3, source_sha256='another-source')
    (manifest.parent/'coverage.json').write_text('{}')
    with pytest.raises(ValueError, match='coverage differs'):
        admit_source(tmp_path, recipe, True)


def test_expanding_evaluation_preserves_both_prior_recipes_and_sealed_training(tmp_path, monkeypatch, cutoff):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_control_curriculum_10x as pipeline
    recipe = dict(cutoff[0], weighted_panel_games=1000, deals_sha256=pipeline.DEALS_SHA256)
    two_panel = dict(recipe, deals_sha256=pipeline.PREVIOUS_DEALS_SHA256, ten_deck_panel_games=2000)
    path = tmp_path/'protocol.json'
    # Use the production recipe encoding and start before either amendment.
    path.unlink()
    pipeline.pin(path, two_panel)
    original = path.read_bytes()
    pipeline.pin_recipe(path, recipe)
    primary_only = path.read_bytes()
    pipeline.admit_source(tmp_path, recipe, True)
    cutoff_receipt = (tmp_path/'generation-cutoff.json').read_bytes()
    expanded = dict(recipe, weighted_panel_games=10_000, deals_sha256={'weighted':pipeline.WEIGHTED_10K_DEALS_SHA256})
    with pytest.raises(ValueError, match='Resume data changed'):
        pipeline.pin_recipe(path, dict(expanded, seed=100))
    pipeline.pin_recipe(path, expanded)
    pipeline.pin_recipe(path, expanded)
    pipeline.admit_source(tmp_path, expanded, True)
    assert (tmp_path/'generation-cutoff.json').read_bytes() == cutoff_receipt
    assert (tmp_path/'before-weighted-only/protocol.json').read_bytes() == original
    assert (tmp_path/'before-10000-games/protocol.json').read_bytes() == primary_only
    assert pipeline.read(path) == expanded
    with pytest.raises(ValueError, match='Resume data changed'):
        pipeline.pin_recipe(path, recipe)


def test_weighted_result_requires_distinct_paired_seeds_even_if_logical_game_count_matches(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_control_curriculum_10x as pipeline
    rows = [dict(index=4*b+i,block_id=b,seed=100+b,learner_seat=i//2,starting_player=f'P{i%2}',
                 decks=['a','b'],learner_checkpoint_sha256='trained',opponent_checkpoint_sha256=pipeline.CONTROL)
            for b in range(2) for i in range(4)]
    recipe={'weighted_panel_games':8, 'deals_sha256':{'weighted':'deals'}}
    def publish():
        write(tmp_path/'protocol.json',dict(deal_sha256=recipe['deals_sha256'],
                                           schedules={'weighted':pipeline.digest_object(rows)}))
        write(tmp_path/'weighted/schedule.json',rows)
    publish()
    assert pipeline.verify_weighted_schedule(tmp_path,recipe,'trained')==2
    for row in rows: row['seed']=100
    publish()
    with pytest.raises(ValueError,match='paired deal schedule'):
        pipeline.verify_weighted_schedule(tmp_path,recipe,'trained')


def test_trainer_uses_all_sealed_parents_and_full_presentation_dose(tmp_path, monkeypatch, cutoff):
    _, manifest, source_sha, counts, seal = cutoff
    parent = tmp_path/'policy.keras'
    write(parent, 'test weights')
    write(parent.with_suffix('.manifest.json'), {})
    replay = tmp_path/'replay.json'
    write(replay, {})
    rows = {(p,f): [dict(parent_id=f'{f}-{i}',family=f) for i in range(n if p == 'training' else 1)]
            for p in ('training','validation') for f,n in counts.items()}
    packed = tmp_path/'packed/dataset.json'
    write(packed,dict(families=list(counts), checkpoint_sha256='control', source_manifest_sha256=source_sha,
                      shards=[dict(partition=p,family=f) for p,f in rows]))
    monkeypatch.setattr(tactical_stage, 'training_shards', lambda *args, partition='training':
                        [(tmp_path/f,len(rs)) for (p,f),rs in rows.items() if p==partition])
    monkeypatch.setattr(tactical_stage, 'read_rows', lambda path,s: rows[s['partition'],s['family']])
    opts = SimpleNamespace(replay=replay, tactical=packed, parent=parent, parent_sha256='control', parents_per_routine=3,
        cutoff_source=manifest, require_all_families=False, protocol='fixed-dose', min_tactical_presentations=8,
        seed=42, device='cpu', max_tactical_passes=2, max_parent_presentations=2, tactical_batch_size=2,
        batch_size=2, replay_validation_samples=4, updates=None, checkpoints=1, reserve_gib=0, learning_rate=.001,
        replay_ce_tolerance=.02)
    pools={p: [(tmp_path/'replay-shard',4)] for p in ('training','validation')}
    admission=({'encoder': {'fingerprint':'test'}}, None, pools)
    protocol=tactical_stage.BoundedStage(opts,admission).protocol
    assert protocol['distinct_training_parents']==5 and protocol['tactical_presentations']==8
    assert protocol['cutoff_sha256']==seal and protocol['registered_parents_by_family']==counts
    with pytest.raises(ValueError, match='requested independent parents'):
        tactical_stage.BoundedStage(SimpleNamespace(**dict(vars(opts),cutoff_source=None)),admission)
    rows['training','one'][1]['parent_id']='one-0'
    with pytest.raises(ValueError, match='requested independent parents'):
        tactical_stage.BoundedStage(opts,admission)
