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

    def activate_control(self):
        return self.write('rl-control.json', dict(rl_directory='universal-ppo', reward='universal',
            control='Experiment E · round 50', control_sha256='frozen-e',
            initial_policy_sha256='selected-mixed', scorer_sha256='universal-scorer',
            weights={'cards': .15, 'creatures': .40, 'life': .30, 'mana': .10, 'resources': .05},
            unit='universal-run.service'))

    def test_universal_selector_supersedes_old_service_phase_and_results(self):
        self.write('pipeline-status.json', dict(stage='reward_coverage_and_50k_ppo', status='blocked', error='archived failure'))
        self.write('rl-progress.json', dict(phase='diagnostic_primary'))
        self.write('rl-diagnostics/primary/progress.json', dict(completed=3400, total=4988))
        self.write('rl-completion.json', dict(success=True, scheduled_training_games=40000))
        self.write('supervised/selection.json', dict(status='selected', winner=dict(update=1000, model_sha256='selected-mixed')))
        self.activate_control()
        with patch.object(progress, 'service_state', return_value=None) as svc:
            pending = progress.snapshot(self.root, 'archived-d.service')
            svc.assert_called_once_with('universal-run.service')
        self.assertEqual((pending['run']['status'], pending['run']['stage']), ('pending', 'ppo'))
        self.assertEqual(pending['ppo']['diagnostics'], {})
        self.assertEqual(pending['run']['name'], 'Experiment F')
        self.assertEqual(pending['run']['directory'], self.root.name)
        self.assertIsNone(pending['ppo']['training_games'])
        self.assertEqual(pending['supervised']['selected']['sha256'], 'selected-mixed')
        self.write('universal-ppo/rl-progress.json', dict(phase='training', round=1))
        active = self.get()
        self.assertEqual((active['run']['phase'], active['run']['status']), ('training', 'running'))
        self.assertEqual(active['ppo']['training_games'], 0)
        self.assertEqual(active['ppo']['recipe']['control_sha256'], 'frozen-e')
        self.assertEqual(active['ppo']['recipe']['control'], 'Control')
        page = (Path(progress.__file__).parent / 'curriculum_progress.html').read_text()
        self.assertIn('<h1>Experiment F</h1>', page)
        self.assertIn('<title>Experiment F</title>', page)

    def test_weighted_comparison_excludes_archived_scores_counts_and_skips(self):
        self.activate_control()
        sub = 'universal-ppo/'
        self.write(sub + 'rl-protocol.json', dict(config={'rounds': 50}, training_games=40000,
            mirror_holdout_games=9000, final_holdout_games=1000, monitoring_replays=2000,
            frozen_evaluation_games={'weighted': 1000, 'hartford': 2000}, frozen_measurements=[10, 25, 50]))
        self.write(sub + 'rl-progress.json', dict(phase='hartford_evaluation', round=50))
        self.write(sub + 'rl/report.json', dict(rounds=[dict(round=50, cohorts=dict(partitions={'training':40000,'validation':9000}))]))
        overall = dict(games=1000, score=.52, wins=510, losses=470, draws=20, score_ci95=[.505,.535])
        stats = dict(scheduled=1000, natural=980, wins=500, losses=460, draws=20, incomplete=20,
                     natural_score=510/980, natural_score_ci95=[.505,.535])
        for n in (10, 25, 50):
            self.write(sub + f'rl/versus-control/weighted/round-{n:04d}.json', dict(round=n, pool='weighted',
                       opponent_name='Control', opponent_sha256='frozen-e', overall=stats,
                       combo_learner=dict(scheduled=96,natural=92,natural_score=.46)))
            self.write(sub + f'rl/frozen-opponent/round-{n:04d}/summary.json',
                       dict(round=n, opponent_checkpoint_sha256='frozen-e', overall=overall))
        self.write(sub + 'rl/hartford-opponent/round-0050/summary.json', dict(round=50, opponent_checkpoint_sha256='frozen-e',
                   scheduled=2000, overall={'games':1995}, skipped=5, skip_reasons={'illegal_action':5}))
        self.write(sub + 'rl/versus-control/hartford/round-0050.json', dict(round=50, pool='hartford',
                   opponent_name='Control', opponent_sha256='frozen-e', overall=stats))
        s = self.get()
        self.assertEqual(s['stages'][-1]['completed'], 50000)
        self.assertEqual(s['run']['phase'], 'finalizing')
        self.assertNotIn('supplemental', s['ppo']['skipped']['buckets'])
        self.assertEqual(s['ppo']['skipped']['reasons'], {})
        self.assertEqual(s['ppo']['monitoring_games'], 2000)
        self.assertEqual([r['round'] for r in s['ppo']['evaluations']], [10,25,50])
        self.assertEqual({r['pool'] for r in s['ppo']['evaluations']}, {'weighted'})
        self.assertEqual(s['ppo']['evaluations'][-1]['overall']['natural_score_ci95'], [.505,.535])
        self.assertEqual(s['ppo']['evaluations'][-1]['combo_learner']['natural'], 92)
        self.write(sub + 'rl/versus-control/weighted/round-0050.json', dict(round=50, pool='weighted',
                   opponent_name='Control', opponent_sha256='archived-imitation', overall=stats))
        self.assertEqual([r['round'] for r in self.get()['ppo']['evaluations']], [10,25])
        self.write(sub + 'rl-completion.json', dict(success=True, completed_rounds=50, secondary_hartford_games=2000))
        self.write(sub + 'rl-progress.json', dict(phase='complete'))
        done = self.get()
        self.assertEqual(done['run']['status'], 'completed')
        self.assertNotIn('hartford_games', done['ppo'])
        self.assertNotIn('hartford_games_total', done['ppo'])

    def test_skip_counts_survive_round_commit_without_counting_receipts_twice(self):
        self.activate_control()
        root = 'universal-ppo/rl'
        live = root + '/rollouts/round-0005'
        self.write('universal-ppo/rl-progress.json', dict(phase='training', round=5))
        self.write(root + '/report.json', dict(rounds=[dict(round=4, cohorts=dict(partitions={'training':800,'validation':200}))]))
        schedule = [dict(index=i, seed=10000+i, partition=part)
                    for i, part in ((4703, 'training'), (4704, 'training'), (4705, 'validation'))]
        self.write(live + '/schedule.json', schedule)
        self.write(live + '/results/game-004703.json', {})
        receipts = []
        for deal in schedule[1:]:
            skip = dict(deal, status='skipped', skip_reason='unsupported_observation')
            receipts.append(skip)
            self.write(live + f"/results/game-{deal['index']:06d}.json", skip)
            path = self.write(live + f"/skipped/game-{deal['index']:06d}.json", skip)
            os.utime(path, (deal['index'], deal['index']))
        self.write(live + '/skipped/game-004701.json', dict(receipts[0], index=4701))
        self.write(live + '/skipped/game-004703.json', dict(receipts[0], index=4703))
        self.write(live + '/skipped/game-004702.json', {})
        current = self.get()['ppo']
        self.assertEqual((current['training_games'], current['holdout_games']), (802, 201))
        self.assertEqual(current['skipped']['buckets']['training'], 1)
        self.assertEqual(current['skipped']['buckets']['validation'], 1)
        self.assertEqual(current['skipped']['latest']['index'], 4705)
        self.assertEqual(current['skipped']['reasons'], {'unsupported_observation': 2})
        self.write(root + '/rounds/round-0005/skipped.json', dict(games=receipts))
        self.write(root + '/report.json', dict(rounds=[
            dict(round=4, cohorts=dict(partitions={'training':800,'validation':200})),
            dict(round=5, cohorts=dict(partitions={'training':2,'validation':1}, skipped=2,
                 skipped_partitions={'training':1,'validation':1}, skip_reasons={'unsupported_observation':2}))]))
        committed = self.get()['ppo']
        self.assertEqual(committed['skipped'], current['skipped'])
        self.assertEqual((committed['training_games'], committed['holdout_games']), (802,201))

    def test_control_evaluation_skips_count_once_as_attempts_without_affecting_scores(self):
        self.activate_control()
        root = 'universal-ppo/rl'
        self.write('universal-ppo/rl-protocol.json', dict(config=dict(rounds=50), frozen_measurements=[10,25,50]))
        self.write('universal-ppo/rl-progress.json', dict(phase='frozen_evaluation', round=50))
        live = root + '/frozen-opponent/round-0050'
        good = dict(index=1, seed=123, partition='evaluation', opponent_checkpoint_sha256='frozen-e')
        wrong = dict(good, index=2, opponent_checkpoint_sha256='different')
        self.write(live + '/schedule.json', [good, wrong])
        for deal in (good, wrong):
            row = dict(deal, status='skipped', skip_reason='illegal_action')
            self.write(live + f"/skipped/game-{deal['index']:06d}.json", row)
        self.write(live + '/results/game-000001.json', {})
        active = self.get()['ppo']
        self.assertEqual((active['endpoint_games'], active['skipped']['buckets']['endpoint']), (1,1))
        self.assertEqual(active['skipped']['reasons'], {'illegal_action':1})
        self.assertEqual(active['evaluations'], [])
        self.write(live + '/summary.json', dict(scheduled=1000, skipped=1,
                   skip_reasons={'illegal_action':1}, opponent_checkpoint_sha256='frozen-e', overall=dict(games=999)))
        done = self.get()['ppo']
        self.assertEqual((done['endpoint_games'], done['skipped']['buckets']['endpoint']), (1000,1))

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
