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
