"""Receipt boundaries for the read-only experiment monitor."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import curriculum_progress as progress


class ProgressTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    def start(self, stage):
        return self.write('pipeline-status.json', dict(status='running', stage=stage, started_unix=time.time()))

    def get(self):
        return progress.snapshot(self.root, '')

    def test_missing_failed_and_stale_remain_distinct(self):
        self.assertEqual(self.get()['run']['status'], 'unknown')
        path = self.write('pipeline-status.json', dict(status='running', stage='native_replay_and_packing',
                                                     started_unix=100))
        os.utime(path, (100, 100))
        snap = self.get()
        self.assertEqual(snap['run']['status'], 'stale')
        self.assertIsNone(snap['packing']['parents'])
        self.write('pipeline-status.json', dict(status='blocked', stage='native_replay_and_packing',
                                               error='native replay failed'))
        self.assertEqual(self.get()['run']['error'], 'native replay failed')
        self.start('reward_coverage_and_50k_ppo')
        with patch.object(progress, 'service_state', return_value='failed'):
            self.assertEqual(self.get()['run']['status'], 'failed')

    def test_live_packing_uses_current_shards_and_log_tail(self):
        self.start('native_replay_and_packing')
        path = self.root / '.tactical-test/output/training-00000'
        path.mkdir(parents=True)
        self.write('.tactical-test/output/training-00000/row-metadata.jsonl', {})
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (512,), }"
        (path / 'sample_weight.npy').write_bytes(b'\x93NUMPY\x01\x00' + len(header).to_bytes(2, 'little') + header)
        (self.root / 'pipeline.log').write_text('x' * 100000 + '\nNative replay and encoding verified for 1,000 of 45,600 parents\n')
        pack = self.get()['packing']
        self.assertEqual([pack[k] for k in ('parents', 'parents_total', 'shards', 'atomic_labels')],
                         [1000, 45600, 1, 512])

    def test_primary_progress_is_independent_of_training_and_missing_waves(self):
        self.write('pipeline-protocol.json', dict(rl_training_games=40000, rl_mirror_games=9000, rl_endpoint_games=1000))
        self.start('reward_coverage_and_50k_ppo')
        self.write('rl-progress.json', dict(phase='diagnostic_primary', updated_unix=time.time()))
        self.write('rl-diagnostics/primary/progress.json', dict(completed=650, total=4988))
        snap = self.get()
        self.assertEqual(snap['run']['phase_progress']['completed'], 650)
        self.assertEqual(snap['stages'][-1]['completed'], 0)
        self.assertEqual(snap['stages'][-1]['total'], 50000)
        self.assertIsNone(snap['ppo']['diagnostics']['secondary']['completed'])
        self.write('rl-progress.json', dict(phase='diagnostic_supplement', wave=2, guided=False))
        self.write('rl-diagnostics/frozen-001/report.json', dict(games=50))
        self.write('rl-diagnostics/frozen-002/progress.json', dict(completed=10, total=90))
        s = self.get()
        self.assertEqual(s['run']['phase_progress']['completed'], 10)
        self.assertEqual(s['ppo']['diagnostics']['secondary'], dict(completed=60, total=140))

    def test_rounds_do_not_double_count_and_endpoint_excludes_monitoring(self):
        self.start('reward_coverage_and_50k_ppo')
        self.write('rl-protocol.json', dict(config=dict(rounds=50), frozen_measurements=[10, 25, 50]))
        self.write('rl-progress.json', dict(phase='training', round=11))
        self.write('rl/report.json', dict(rounds=[dict(round=10, cohorts=dict(partitions=dict(training=800, validation=200)))]))
        game_root = 'rl/rollouts/round-0011'
        self.write(game_root + '/schedule.json', [dict(index=31, partition='validation'), dict(index=92, partition='training')])
        self.write(game_root + '/results/game-000031.json', {})
        self.write('rl/frozen-opponent/round-0010/summary.json', dict(overall=dict(games=1000)))
        rl = self.get()['ppo']
        self.assertEqual([rl[k] for k in ('training_games', 'holdout_games', 'monitoring_games', 'endpoint_games')],
                         [800, 201, 1000, 0])
        self.write('rl/report.json', dict(rounds=[
            dict(round=10, cohorts=dict(partitions=dict(training=800, validation=200))),
            dict(round=11, cohorts=dict(partitions=dict(training=800, validation=200)))]))
        self.assertEqual(self.get()['ppo']['holdout_games'], 400)
        self.write('rl-progress.json', dict(phase='frozen_evaluation', round=50))
        self.write('rl/frozen-opponent/round-0050/results/game-000044.json', {})
        rl = self.get()['ppo']
        self.assertEqual((rl['monitoring_games'], rl['endpoint_games']), (1000, 1))

    def test_supervised_arms_use_their_own_scores_and_selected_checkpoint(self):
        self.start('supervised_pretraining')
        self.write('supervised/protocol.json', dict(updates=20))
        baseline = dict(update=0, tactical=dict(family_macro=.45), replay=dict(cross_entropy=.9))
        for name, macro in [('replay-only', .48), ('mixed', .63)]:
            entry = dict(update=20, tactical=dict(family_macro=macro), replay=dict(cross_entropy=.87),
                         model_sha256=name + '-sha')
            self.write('supervised/' + name + '/result.json', dict(updates=20, baseline=baseline, history=[entry]))
        self.write('supervised/selection.json', dict(status='selected', winner=entry, baseline=baseline,
                   checkpoint='selected/policy.keras', tactical_gain_over_imitation=.18, tactical_gain_over_control=.15))
        s = self.get()['supervised']
        self.assertEqual(s['baseline']['tactical_macro'], .45)
        self.assertEqual(s['arms']['replay-only']['checkpoints'][0]['tactical_macro'], .48)
        self.assertEqual((s['selected']['sha256'], s['selected']['gain_over_control']), ('mixed-sha', .15))
        self.write('supervised/selection.json', dict(status='blocked', reason='No eligible candidate'))
        run = self.get()['run']
        self.assertEqual((run['status'], run['error']), ('failed', 'No eligible candidate'))

    def test_diversity_requires_exact_manifest_pin(self):
        self.write('data/full/manifest.json', dict(records_sha256='abc', independent_parents=30,
                   challenge=dict(families=['combat'], quotas=dict(training=10, test=10, validation=10))))
        self.write('data/full/coverage.json', dict(independent_parents_by_family_partition={'combat/' + p: 10 for p in progress.PARTS}))
        self.write('dashboard/diversity.json', dict(source_records_sha256='previous', decision_cards=27))
        self.assertIsNone(self.get()['curriculum']['diversity']['decision_cards'])
        self.write('dashboard/diversity.json', dict(source_records_sha256='abc', decision_cards=32))
        self.assertEqual(self.get()['curriculum']['diversity']['decision_cards'], 32)


if __name__ == '__main__':
    unittest.main()
