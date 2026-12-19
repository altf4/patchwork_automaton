"""Focused checks for the canonical-device verifier repair; no games/models."""
import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


_spec = importlib.util.spec_from_file_location('hartford_final_audit', Path(__file__).with_name('audit_results.py'))
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

# Full-model digests and the device/placement subset observed in the four
# completed acceptance/main initial/final inference summaries. The final audit
# independently obtains the expected digest from the original saved model.
OBSERVED_MODEL_DIGESTS = (
    '7b60c9e5bb055497c722fe714023395eb40c80d434de66fc44779850190845ed',
    'cac0aa3406ed6daa553b3e86facc69e22a593de5d12cee2ec6e9efdffd9af6e4',
    '7b60c9e5bb055497c722fe714023395eb40c80d434de66fc44779850190845ed',
    '534d05e5b178f5335635c59c7f1823e907ff54398673fb4557a998207281cdb0',
)
CPU_PLACEMENT = '/job:localhost/replica:0/task:0/device:CPU:0'


def observed_snapshot(digest=OBSERVED_MODEL_DIGESTS[0]):
    replica = dict(weights_sha256=digest, version=0, device='/CPU:0', visible_gpus=[],
                   model_variable_devices=[CPU_PLACEMENT],
                   output_placements={key: CPU_PLACEMENT for key in ('logits', 'value', 'memory_out')})
    return dict(weights_sha256=digest, version=0, device='/CPU:0',
                replicas=[copy.deepcopy(replica), copy.deepcopy(replica)])


class CanonicalCpuAuditTests(unittest.TestCase):
    def test_all_four_observed_canonical_cpu_snapshots_pass(self):
        for digest in OBSERVED_MODEL_DIGESTS:
            with self.subTest(digest=digest):
                audit.validate_inference_snapshot(observed_snapshot(digest), digest)

    def test_group_gpu_or_noncanonical_device_is_rejected(self):
        for device in ('/GPU:0', 'cpu', None):
            row = observed_snapshot(); row['device'] = device
            with self.subTest(device=device), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_group_model_mismatch_is_rejected(self):
        row = observed_snapshot(); row['weights_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_group_version_mismatch_is_rejected(self):
        for version in (1, None, False):
            row = observed_snapshot(); row['version'] = version
            with self.subTest(version=version), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_wrong_replica_count_is_rejected(self):
        for count in (0, 1, 3):
            row = observed_snapshot(); row['replicas'] = [copy.deepcopy(row['replicas'][0]) for _ in range(count)]
            with self.subTest(count=count), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_changed_replica_weights_or_version_is_rejected(self):
        for key, value in (('weights_sha256', '0' * 64), ('version', 1)):
            row = observed_snapshot(); row['replicas'][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_replica_gpu_device_or_visible_gpu_is_rejected(self):
        for key, value in (('device', '/GPU:0'), ('visible_gpus', ['PhysicalDevice:GPU:0'])):
            row = observed_snapshot(); row['replicas'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_non_cpu_or_missing_variable_placement_is_rejected(self):
        for value in ([], ['/job:localhost/replica:0/task:0/device:GPU:0']):
            row = observed_snapshot(); row['replicas'][0]['model_variable_devices'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_non_cpu_or_missing_output_placement_is_rejected(self):
        for value in ({}, {'logits': '/device:GPU:0'}, {'value': CPU_PLACEMENT}):
            row = observed_snapshot(); row['replicas'][1]['output_placements'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.validate_inference_snapshot(row, OBSERVED_MODEL_DIGESTS[0])

    def test_streaming_proof_uses_explicit_historical_control(self):
        launch = dict(recovery=dict(control='/new-audit-only-control'),
                      streaming_input_control='/original-streaming-control')
        with patch.object(audit, 'read', side_effect=RuntimeError('stop after path resolution')) as read:
            with self.assertRaisesRegex(RuntimeError, 'stop after path'):
                audit.audit_streaming_inputs(Path('/base'), Path('/selected'), launch)
        read.assert_called_once_with(Path('/original-streaming-control/packing-validation.json'))

    def test_old_streaming_launch_keeps_original_fallback(self):
        launch = dict(recovery=dict(control='/original-streaming-control'))
        with patch.object(audit, 'read', side_effect=RuntimeError('stop after path resolution')) as read:
            with self.assertRaisesRegex(RuntimeError, 'stop after path'):
                audit.audit_streaming_inputs(Path('/base'), Path('/selected'), launch)
        read.assert_called_once_with(Path('/original-streaming-control/packing-validation.json'))


if __name__ == '__main__':
    unittest.main()
