import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import serve_control_curriculum_progress as monitor


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_reads_live_generation_with_pilot_and_heldout_kept_separate(tmp_path):
    data = tmp_path/'data'
    data.mkdir()
    with sqlite3.connect(data/'progress.sqlite') as db:
        db.executescript('CREATE TABLE protocol(spec); CREATE TABLE records(family,part,stage);'
                         'CREATE INDEX cell ON records(family,part,stage);')
        spec = dict(families=['combat','combo_execution'], full_training=10000, validation=100, test=100)
        db.execute('INSERT INTO protocol VALUES(?)',(json.dumps(spec),))
        db.executemany('INSERT INTO records VALUES(?,?,?)',[('combat','training','pilot'),
            ('combat','training','full'),('combat','validation','pilot'),('combo_execution','test','full')])
    snap = monitor.snapshot(tmp_path)
    g = snap['generation']
    assert g['totals'] == dict(training=2, validation=1, test=1)
    assert g['routines']['combo_execution'] == dict(training=0, validation=0, test=1)
    assert g['targets'] == dict(training=20000, validation=200, test=200)
    assert snap['stage'] == 'generating'
    assert not (tmp_path/'supervised').exists()


def test_early_publication_shows_actual_counts_against_original_targets(tmp_path):
    cutoff = dict(format='tactical-curriculum-cutoff-v1', protocol_sha256='spec', highest_record_id=14500,
                  training_by_family={'combat':10000, 'combo_pivot':4100}, validation_per_family=100,
                  test_per_family=100)
    seal = tmp_path/'data/cutoff.json'
    write(seal, cutoff)
    quotas = dict(training=10000, validation=100, test=100)
    manifest = dict(independent_parents=14500,
                    production=dict(cutoff_sha256=hashlib.sha256(seal.read_bytes()).hexdigest(), protocol_sha256='spec'),
                    challenge=dict(families=['combat','combo_pivot'], quotas=quotas,
                                   training_by_family=cutoff['training_by_family']))
    write(tmp_path/'data/full/manifest.json', manifest)
    generation = monitor.snapshot(tmp_path)['generation']
    assert generation['cutoff'] and generation['published']
    assert generation['totals']==dict(training=14100, validation=200, test=200)
    assert generation['targets']==dict(training=20000, validation=200, test=200)
    assert generation['routines']['combo_pivot']['training']==4100
    manifest['challenge']['training_by_family']['combo_pivot'] = 10000
    write(tmp_path/'data/full/manifest.json', manifest)
    with pytest.raises(ValueError, match='differs from its generation cutoff'):
        monitor.generation(tmp_path)


def test_packing_and_registered_dose_are_not_reported_as_consumed_too_early(tmp_path):
    write(tmp_path/'pipeline-status.json', dict(stage='packing', status='running'))
    (tmp_path/'pipeline.log').write_text('Native replay and encoding verified for 29,000 of 387,600 parents\n')
    snap = monitor.snapshot(tmp_path)
    assert snap['packing'] == dict(published=False, parents=29000, target=387600)
    write(tmp_path/'packed/dataset.json', dict(parents_without_labels={}, shards=[dict(parents=['a','b'],samples=7)]))
    write(tmp_path/'supervised/protocol.json', dict(updates=10900, distinct_training_parents=380000,
        distinct_tactical_rows=950000, tactical_presentations=1106690, min_tactical_presentations=1106690))
    write(tmp_path/'supervised/mixed/progress.json', dict(update=100))
    snap = monitor.snapshot(tmp_path)
    assert snap['packing']['decisions'] == 7
    assert snap['training']['updates'] == 100 and not snap['training']['selected']
    assert snap['training']['completed_presentations'] is None


def test_live_evaluation_validates_identities_and_counts_learner_outcomes(tmp_path):
    candidate = 'a'*64
    d = tmp_path/'head-to-head/weighted'
    for i, extra in enumerate((
            dict(status='loss',learner_won=True,draw=False),dict(status='win',learner_won=False,draw=False),
            dict(status='draw',learner_won=False,draw=True),dict(status='draw',adjudicated=True,draw=True),
            dict(status='error',error='unrepresentable'))):
        row = dict(index=i, opponent_checkpoint_sha256=monitor.CONTROL, learner_checkpoint_sha256=candidate, **extra)
        write(d/'results'/f'game-{i:06d}.json', row)
    write(d/'skipped/game-000004.json',dict(index=4))
    v = monitor.panel(d, candidate, 1000)
    assert v == dict(final=False,target=1000,completed=5,wins=1,losses=1,draws=1,skipped=1,score=.5,ci=None)
    with pytest.raises(ValueError, match='different checkpoint'):
        monitor.panel(d, 'b'*64, 1000)


def test_only_weighted_results_are_read_and_required_for_completion(tmp_path):
    candidate = 'b'*64
    winner = dict(model_sha256=candidate,update=10000,tactical={'family_macro':.55})
    write(tmp_path/'supervised/selection.json', dict(status='selected',winner=winner,baseline={'tactical':{'family_macro':.4}}))
    write(tmp_path/'supervised/protocol.json',dict(tactical_presentations=1106690,distinct_training_parents=380000))
    summary = dict(learner_checkpoint_sha256=candidate,opponent_checkpoint_sha256=monitor.CONTROL,opponent_name='Control',
                   overall=dict(scheduled=1000,wins=995,losses=2,draws=2,skipped=1,natural_score=.997,natural_score_ci95=[.99,1.]))
    write(tmp_path/'head-to-head/weighted/summary.json',summary)
    snap = monitor.snapshot(tmp_path)
    assert snap['stage']=='evaluating' and snap['training']['completed_presentations']==1106690
    assert list(snap['panels'])==['weighted']
    assert snap['panels']['weighted']['ci']==[.99,1.]
    write(tmp_path/'completion.json',dict(success=True))
    assert monitor.snapshot(tmp_path)['status']=='complete'
    write(tmp_path/'head-to-head/ten-deck/summary.json', dict(opponent_name='Archived'))
    assert monitor.snapshot(tmp_path)['panels']==snap['panels']


def test_expanded_weighted_protocol_and_results(tmp_path):
    candidate = 'c'*64
    recipe = dict(weighted_panel_games=10000, control_sha256=monitor.CONTROL, deals_sha256={'weighted':'deals'})
    write(tmp_path/'protocol.json', recipe)
    panel = monitor.snapshot(tmp_path)['panels']['weighted']
    assert panel['target'] == 10000 and panel['completed'] == 0 and not panel['final']
    winner = dict(model_sha256=candidate, update=14000, tactical={'family_macro':.65})
    write(tmp_path/'supervised/selection.json', dict(status='selected', winner=winner))
    protocol = dict(learner_checkpoint_sha256=candidate, opponent_checkpoint_sha256=monitor.CONTROL,
                    deal_sha256={'weighted':'deals'})
    write(tmp_path/'head-to-head/protocol.json', protocol)
    summary = dict(learner_checkpoint_sha256=candidate, opponent_checkpoint_sha256=monitor.CONTROL, opponent_name='Control',
                   panel='weighted', overall=dict(scheduled=10000, wins=5240, losses=4550, draws=10, natural=9800,
                   skipped=3, natural_score=.5352, natural_score_ci95=[.51,.54]), including_adjudicated={'score':.50})
    path = tmp_path/'head-to-head/weighted/summary.json'
    write(path, summary)
    panel = monitor.snapshot(tmp_path)['panels']['weighted']
    assert panel['final'] and panel['target'] == panel['completed'] == 10000
    assert panel['score'] == .5352 and panel['ci'] == [.51,.54]
    write(path, dict(summary, overall=dict(summary['overall'], scheduled=1000)))
    with pytest.raises(ValueError, match='registered game count'):
        monitor.snapshot(tmp_path)
    write(tmp_path/'head-to-head/protocol.json', dict(protocol, deal_sha256={'weighted':'old-deals'}))
    with pytest.raises(ValueError, match='registered protocol'):
        monitor.snapshot(tmp_path)
