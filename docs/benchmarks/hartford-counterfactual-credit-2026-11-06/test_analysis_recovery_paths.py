"""Analysis-only recovery keeps original fits immutable and fetches both result paths."""
import base64
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def load(name):
    spec=importlib.util.spec_from_file_location('counterfactual_recovery_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


audit=load('audit')
manage=load('manage')


class AnalysisRecoveryPathTests(unittest.TestCase):
    def fixture(self,base,separate=True):
        def write(path,value):
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value));return path
        old=base/'results-v3';learning=old/'learning';selected=base/'results-analysis-v4/result.json' if separate else learning/'result.json'
        dataset=write(old/'collection/dataset.json',{'roots':[]})
        write(old/'collection/raw-evidence.bin',{'preserved':'collection'})
        acceptance=write(base/'acceptance-v3/dataset.json',{'roots':[]})
        write(acceptance.parent/'original-root.json',{'preserved':'acceptance'})
        preparation=write(learning/'preparation.json',{'input_hashes':{},'sufficient_coverage':False})
        parent=base/'parent';write(parent/'state.json',{'trainer_rng_state':{}})
        for name in ('optimizer.npz','critic-optimizer.npz'):
            np.savez(parent/name,v0=np.array(10),v1=np.array(.0001))
        fits={};fit_hashes={}
        for branch in ('anchor','counterfactual'):
            fits[branch]={'status':'skipped_insufficient_coverage','production_updates':0}
            fit_hashes[branch]=audit.sha(write(learning/'branches'/branch/'fit.json',fits[branch]))
        result=dict(passed=True,production_updates=0,status='insufficient_coverage',dataset_sha256=audit.sha(dataset),
                    preparation_sha256=audit.sha(preparation),replicates_per_bank=16,eta=1.,input_hashes={},roots=[],
                    coverage={s:dict(attempts=100,eligible=0,focal_decks=[]) for s in ('training','validation')},fits=fits,fit_hashes=fit_hashes)
        write(selected,result)
        if separate:
            (learning/'result.json').write_bytes(b'{"original_partial_result": [')
        preserved=write(base/'preservation.json',{})
        spec=write(base/'spec-v4.json',dict(dataset=str(dataset),protected_files={},parent_checkpoint=str(parent)))
        control=base/'launch-v4'
        for i,name in enumerate(('focused-tests','analyze')):
            write(control/f'phase-{i:02}-{name}.json',dict(status='complete',name=name))
        guard=base/'guard-v4'
        write(guard/'guard-status.json',dict(status='exited',child_exit_code=0,guard_exit_code=0,limits=dict(min_available_mib=1536,memory_grace_seconds=5)))
        (guard/'host-memory-samples.jsonl').write_text(json.dumps({'available_memory_bytes':4*2**30})+'\n')
        (guard/'runner.log').write_text('analysis complete\n')
        recovery=base/'analysis-recovery';failed=write(base/'failure-v3.json',{'error':'original export error'})
        evidence=write(recovery/'fit-proof.json',{'immutable':True})
        amendment=write(recovery/'amendment.json',dict(resolved_failure_path=str(failed),resolved_failure_sha256=audit.sha(failed),preserved_original_files={str(evidence):audit.sha(evidence)}))
        validation_log=recovery/'tests.log';validation_log.write_text('focused tests pass\n')
        test_result=write(recovery/'test-result.json',{'log_hashes':{str(validation_log):audit.sha(validation_log)}})
        recovery_fields=dict(amendment=str(amendment),amendment_sha256=audit.sha(amendment),resolved_failure_path=str(failed),test_result=str(test_result))
        for name in ('original_guard_status','original_launch_archive','original_inventory'):
            recovery_fields[name]=str(write(recovery/(name+'.json'),{'preserved':name}))
        historical=[write(base/'launch-v3'/f'phase-{i:02}-original.json',{'status':'complete'}) for i in range(6)]
        recovery_fields['historical_completed_phases']={str(path):audit.sha(path) for path in historical}
        old_samples=base/'guard-v3/host-memory-samples.jsonl';old_samples.parent.mkdir()
        old_samples.write_text(json.dumps({'available_memory_bytes':5*2**30})+'\n')
        recovery_fields['failed_attempt_files']={str(old_samples):audit.sha(old_samples)}
        launch=dict(output=str(base),spec=str(spec),result_path=str(selected),failure_path=str(base/'failure-v4.json'),
                    preservation_manifest=str(preserved),preservation_sha256=audit.sha(preserved),operation_hashes={},
                    control=str(control),phases=[{'name':'focused-tests'},{'name':'analyze'}],guard=str(guard),
                    acceptance_dataset=str(acceptance),analysis_recovery=recovery_fields,environment={'PYTHONPATH':''})
        if separate:launch['learning_output']=str(learning)
        result_audit=write(base/'result-audit.json',{'status':'passed'})
        write(base/'preservation-audit.json',dict(status='passed',original_experiment_unchanged=True,after_files=5,
              result_sha256=audit.sha(selected),result_audit_sha256=audit.sha(result_audit)))
        return launch,learning,selected,dataset,acceptance,evidence

    def run_audit(self,launch):
        calls=[]
        def dataset(path,spec,acceptance=False):
            calls.append((str(path),acceptance));return {'status':'passed'}
        with patch.dict(sys.modules,{'collect':SimpleNamespace(audit_dataset=dataset)}),patch.object(audit,'model_arrays',return_value={'critic/dense':np.zeros(1)}):
            result=audit.audit_result(launch)
        return result,calls

    def test_separate_result_audits_original_learning_without_parsing_partial_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            launch,learning,selected,dataset,acceptance,_=self.fixture(Path(temporary))
            partial=(learning/'result.json').read_bytes();result,calls=self.run_audit(launch)
            self.assertEqual(result['status'],'passed');self.assertEqual(result['result_sha256'],audit.sha(selected))
            self.assertEqual(calls,[(str(acceptance),True),(str(dataset),False)])
            self.assertEqual((learning/'result.json').read_bytes(),partial)
            self.assertFalse((selected.parent/'preparation.json').exists())

    def test_legacy_result_parent_is_default_learning_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            launch,learning,selected,*_=self.fixture(Path(temporary),separate=False)
            self.assertNotIn('learning_output',launch)
            result,_=self.run_audit(launch)
            self.assertEqual(result['status'],'passed');self.assertEqual(selected.parent,learning)

    def test_analysis_amendment_failure_and_preserved_fit_evidence_are_enforced(self):
        for changed in ('amendment','resolved_failure_path','preserved_file'):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as temporary:
                launch,_,_,_,_,evidence=self.fixture(Path(temporary))
                path=evidence if changed=='preserved_file' else Path(launch['analysis_recovery'][changed])
                path.write_text('{}')
                with self.assertRaisesRegex(ValueError,'changed|Changed'):
                    self.run_audit(launch)

    def test_fetch_preserves_partial_bytes_fetches_selected_result_and_recovery_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);launch,learning,selected,dataset,acceptance,_=self.fixture(base)
            output=io.StringIO();original_path=list(sys.path)
            fake_audit=SimpleNamespace(audit_result=lambda *a,**kw:{'status':'passed'},sha=audit.sha,read=audit.read,verify=audit.verify)
            try:
                with patch.dict(sys.modules,{'audit':fake_audit}),patch.dict(os.environ,{},clear=False),patch.object(sys,'stdin',io.StringIO(json.dumps(launch))),redirect_stdout(output):
                    exec(compile(manage.FETCH,'manage.FETCH','exec'),{})
            finally:sys.path[:]=original_path
            fetched=json.loads(output.getvalue());files=fetched['files']
            for path in (selected,learning/'result.json',dataset,acceptance):
                key=str(path.relative_to(base));self.assertIn(key,files)
                self.assertEqual(base64.b64decode(files[key]['data']),path.read_bytes())
            recovery=launch['analysis_recovery']
            for name in ('amendment','resolved_failure_path','original_guard_status','original_launch_archive','original_inventory','test_result'):
                self.assertIn(str(Path(recovery[name]).relative_to(base)),files)
            for path in audit.read(recovery['test_result'])['log_hashes']:
                self.assertIn(str(Path(path).relative_to(base)),files)
            for field in ('historical_completed_phases','failed_attempt_files'):
                for path in recovery[field]:self.assertIn(str(Path(path).relative_to(base)),files)
            expected={str(p.relative_to(base)):audit.sha(p) for directory in (learning.parent,acceptance.parent,selected.parent,dataset.parent) for p in directory.rglob('*') if p.is_file()}
            self.assertEqual(fetched['audit']['artifacts'],expected)


if __name__=='__main__':unittest.main()
