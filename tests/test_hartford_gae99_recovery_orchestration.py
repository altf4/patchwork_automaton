"""Recovery cannot retrain completed arms or replay the completed 10K panel."""
import importlib.util
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

OPS=Path(__file__).resolve().parents[1]/'docs/benchmarks/hartford-identity-gae99-ab-2026-11-04'


def load_suite():
    spec=importlib.util.spec_from_file_location('recovery_audit',OPS/'audit_training.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    evaluator=SimpleNamespace(**{key:(lambda *args,**kwargs:None) for key in
        ('input_manifest','load_results','resolved_failures','schedule','validate_recovery','verify_handoffs')})
    spec=importlib.util.spec_from_file_location('recovery_suite',OPS/'recovery_run_suite.py')
    suite=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'audit_training':audit,'evaluate':evaluator}):spec.loader.exec_module(suite)
    return suite


class RecoveryOrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.suite=load_suite();self.events=[]
        self.original=dict(passed=True,games=100000,arms={name:dict(passed=True,games=50000)
            for name in ('control','gae')},observed_at='original timestamp')
        self.audit_path=self.root/'training-audit.json';self.audit_path.write_text(json.dumps(self.original))
        self.audit_bytes=self.audit_path.read_bytes()
        self.launch=dict(project=str(self.root/'project-v1'),control=str(self.root/'new-launch'),
            training_audit=str(self.audit_path),arms={},evaluations={})
        for name in ('control','gae'):
            output=self.root/name;output.mkdir()
            (output/'report.json').write_text(json.dumps(dict(status='complete',completed_games=50000)))
            self.launch['arms'][name]=dict(output=str(output),command=['MUST-NOT-TRAIN-'+name])
        for name in ('head-to-head','control-vs-parent','gae-vs-parent'):
            self.launch['evaluations'][name]=dict(output=str(self.root/name),script=str(OPS/'evaluate.py'))
        self.path=self.root/'launch.json';self.path.write_text(json.dumps(self.launch))
        self.rows={n:dict(index=n) for n in range(10000,20000)}

    def subprocess(self,command,**kwargs):
        if Path(command[1]).name=='audit_training.py':
            self.events.append('reaudit')
            return SimpleNamespace(stdout=json.dumps(dict(self.original,observed_at='fresh timestamp')))
        if Path(command[1]).name!='evaluate.py':raise AssertionError('Unexpected subprocess: '+str(command))
        self.events.append(command[command.index('--comparison')+1]);return SimpleNamespace(stdout='')

    def invoke(self,side_effect=None):
        with patch.object(sys,'argv',['recovery_run_suite.py','--launch',str(self.path)]), \
                patch.object(self.suite,'validate_recovery',return_value={'validated':True}), \
                patch.object(self.suite,'verify_static'), \
                patch.object(self.suite,'input_manifest',return_value=dict(config={'opponent':'parent'},models={'parent':{'sha256':'a'*64}})), \
                patch.object(self.suite,'schedule',return_value=[dict(index=n) for n in range(10000,20000)]), \
                patch.object(self.suite,'resolved_failures',return_value={'original-failure.json':'pinned-sha'}), \
                patch.object(self.suite,'load_results',return_value=self.rows), \
                patch.object(self.suite,'verify_handoffs'), \
                patch.object(self.suite.subprocess,'run',side_effect=side_effect or self.subprocess):
            self.suite.main()

    def test_only_missing_evaluation_work_runs_and_original_audit_remains_byte_identical(self):
        self.invoke()
        self.assertEqual(self.events,['reaudit','control-vs-parent','gae-vs-parent','head-to-head'])
        self.assertEqual(self.audit_path.read_bytes(),self.audit_bytes)
        self.assertTrue((self.root/'new-launch/training-reaudit.json').is_file())
        progress=json.loads((self.root/'progress.json').read_text())
        self.assertEqual((progress['status'],progress['evaluation_games']),('complete',30000))
        self.assertTrue(progress['evaluation_only_recovery'])

    def test_existing_orchestrator_lock_blocks_duplicate_recovery(self):
        with (self.root/'orchestrator.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):self.invoke()
        self.assertEqual(self.events,[])

    def test_incomplete_retained_panel_blocks_all_evaluator_subprocesses(self):
        self.rows.pop(10000)
        with self.assertRaisesRegex(ValueError,'retain all 10K'):self.invoke()
        self.assertEqual(self.events,['reaudit'])

    def test_incomplete_training_cannot_be_restarted(self):
        (self.root/'gae/report.json').write_text(json.dumps(dict(status='running',completed_games=49000)))
        with self.assertRaisesRegex(ValueError,'both completed'):self.invoke()
        self.assertEqual(self.events,[])

    def test_reaudit_failure_blocks_all_endpoint_work(self):
        def fail(command,**kwargs):
            self.subprocess(command,**kwargs);raise subprocess.CalledProcessError(1,command)
        with self.assertRaises(subprocess.CalledProcessError):self.invoke(fail)
        self.assertEqual(self.events,['reaudit'])

    def test_original_audit_mutation_is_detected_before_evaluations(self):
        def changed(command,**kwargs):
            result=self.subprocess(command,**kwargs)
            self.audit_path.write_text(json.dumps(dict(self.original,observed_at='illicit rewrite')))
            return result
        with self.assertRaisesRegex(ValueError,'Original training audit changed'):self.invoke(changed)
        self.assertEqual(self.events,['reaudit'])


if __name__=='__main__':unittest.main()
