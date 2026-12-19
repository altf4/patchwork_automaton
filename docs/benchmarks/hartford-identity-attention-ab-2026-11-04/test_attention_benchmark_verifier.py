"""Focused fail-closed tests for the evidence-backed benchmark verifier repair."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from attention_benchmark import authorize_comparison_reuse, probability_equivalence, sha


class BenchmarkVerifierTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory(prefix='attention-verifier-test-')
        self.addCleanup(self.folder.cleanup)
        self.base=Path(self.folder.name)
        self.original=self.base/'benchmark-v1';self.original.mkdir()
        self.retained=self.original/'original.npz';self.retained.write_bytes(b'original artifact')
        self.diagnostic=self.base/'benchmark-numerical-diagnostic-v1/result.json'
        self.diagnostic.parent.mkdir()
        (self.base/'benchmark-numerical-diagnostic-v1-guard').mkdir()
        (self.base/'benchmark-guard-v1').mkdir()
        (self.base/'benchmark-numerical-diagnostic-v1-guard/guard-status.json').write_text('{"guard_exit_code":0}')
        (self.base/'benchmark-guard-v1/guard-status.json').write_text('{"guard_exit_code":1}')
        check=dict(tolerance_violations=0,atol=1e-10,rtol=1e-10)
        self.evidence=dict(passed=True,benchmark_v1_modified=False,original_benchmark=str(self.original),
            repeated_unchanged_models=dict(reference=dict(preserved_benchmark_comparisons=[dict(logits=dict(tolerance_violations=1))])),
            real_qkv_float64_witnesses=[dict(checks={k:copy.deepcopy(check) for k in ('output','dq','dk','dv')}) for _ in range(8)],
            original_artifact_pins={str(self.retained):sha(self.retained)})
        self.save()

    def save(self):
        self.diagnostic.write_text(json.dumps(self.evidence))

    def test_exact_evidence_allows_verifier_repair(self):
        result=authorize_comparison_reuse(self.original,self.diagnostic)
        self.assertTrue(result['gradient_and_adam_tolerances_unchanged'])
        self.assertFalse(result['production_guards_changed'])

    def test_changed_original_array_blocks(self):
        self.retained.write_bytes(b'changed artifact')
        with self.assertRaisesRegex(ValueError,'changed'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_extra_original_artifact_blocks(self):
        (self.original/'unexpected').write_text('extra')
        with self.assertRaisesRegex(ValueError,'manifest changed'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_absent_original_self_failure_blocks(self):
        self.evidence['repeated_unchanged_models']['reference']['preserved_benchmark_comparisons'][0]['logits']['tolerance_violations']=0
        self.save()
        with self.assertRaisesRegex(ValueError,'strict-verifier flaw'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_failed_float64_gradient_blocks(self):
        self.evidence['real_qkv_float64_witnesses'][4]['checks']['dk']['tolerance_violations']=1
        self.save()
        with self.assertRaisesRegex(ValueError,'mathematical witness failed'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_weakened_float64_threshold_blocks(self):
        self.evidence['real_qkv_float64_witnesses'][4]['checks']['output']['atol']=1e-5
        self.save()
        with self.assertRaisesRegex(ValueError,'mathematical witness failed'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_failed_diagnostic_guard_blocks(self):
        (self.base/'benchmark-numerical-diagnostic-v1-guard/guard-status.json').write_text('{"guard_exit_code":1}')
        with self.assertRaisesRegex(ValueError,'guard did not exit normally'):
            authorize_comparison_reuse(self.original,self.diagnostic)

    def test_probability_gate_accepts_roundoff_and_padding(self):
        result=probability_equivalence([[0.,.1+1e-6,-1e9]],[[0.,.1,-1e9]])
        self.assertLess(result['max_probability_absolute_error'],1e-5)

    def test_probability_gate_blocks_material_drift(self):
        with self.assertRaisesRegex(ValueError,'equivalence gate failed'):
            probability_equivalence([[0.,.01]],[[0.,0.]])


if __name__=='__main__':unittest.main()
