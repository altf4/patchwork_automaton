import json
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

if find_spec('numpy'):
    from patchwork_automaton.replay.cache_hartford_native import digest
    from patchwork_automaton.replay.tactical_stage import fixed_dose_batches, planned_batches, select_candidate


@unittest.skipUnless(find_spec('numpy'), 'requires the neural extra')
class TacticalStageTests(unittest.TestCase):
    def test_replay_receipt_certifies_offline_features_independently_of_live_engine(self):
        from patchwork_automaton.replay.runtime_227 import ACTION_CONTRACT, FEATURE_RUNTIME_REVISION, RUNTIME_REVISION, RUNTIME_SCHEMA
        from patchwork_automaton.replay.staged_readiness import PROTOCOL, RECEIPT_NAME, verify_training_receipt
        self.assertNotEqual(FEATURE_RUNTIME_REVISION, RUNTIME_REVISION)
        feature = dict(revision=FEATURE_RUNTIME_REVISION, schema=RUNTIME_SCHEMA, action_contract=ACTION_CONTRACT)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'dataset.json'
            data = dict(captures=2, counts=dict(responses=13, informative_atomic=10),
                        producer=dict(binary_sha256='producer'),
                        encoder=dict(fingerprint='example', staged_runtime=dict(feature, stages=['declare'])))
            receipt = dict(protocol=PROTOCOL, success=True, runtime=feature, encoder_fingerprint='example',
                           converter_sha256='producer', coverage=dict(captures=2, responses=13, informative_decisions=10))
            def record():
                path.write_text(json.dumps(data))
                receipt['dataset_sha256'] = digest(path)
                (path.parent/RECEIPT_NAME).write_text(json.dumps(receipt))
            record()
            self.assertEqual(verify_training_receipt(path, data), receipt)
            for section in (receipt['runtime'], data['encoder']['staged_runtime']):
                section['revision'] = RUNTIME_REVISION
                record()
                with self.assertRaisesRegex(ValueError,'feature contract'):
                    verify_training_receipt(path, data)
                section['revision'] = FEATURE_RUNTIME_REVISION

    def test_schedule_limits_updates_passes_and_parent_exposure_across_shards(self):
        rows = [[{'family':'alpha', 'parent_id':'a'} for _ in range(25)], [{'family':'alpha', 'parent_id':'a'}, {'family':'beta', 'parent_id':'b'}]]
        opts = dict(seed=12, passes=2, updates=1000, parent_cap=6, batch_size=2)
        batches, counts = planned_batches(rows, **opts)
        self.assertEqual(planned_batches(rows, **opts), (batches, counts))
        self.assertEqual(counts, {'a': 6, 'b': 2})
        from collections import Counter
        appearances = Counter((s, i) for s, batch in batches for i in batch)
        self.assertLessEqual(max(appearances.values()), 2)
        self.assertEqual({rows[s][ids[0]]['family'] for s, ids in batches[:2]}, {'alpha','beta'})
        short, budget = planned_batches(rows, **dict(opts, updates=1))
        self.assertEqual(len(short), 1)
        self.assertLessEqual(sum(budget.values()), 2)

    def test_fixed_dose_covers_all_parents_and_stops_at_registered_exposure(self):
        rows = [[{'family': 'a', 'parent_id': 'a1'}, {'family': 'a', 'parent_id': 'a2'}],
                [{'family': 'b', 'parent_id': 'b1'}, {'family': 'b', 'parent_id': 'b2'}]]
        options = dict(seed=42, parent_cap=2, passes=2, batch_size=2)
        batches = fixed_dose_batches(rows, 5, **options)
        seen = [rows[s][i]['parent_id'] for s, ids in batches for i in ids]
        self.assertEqual(len(seen), 5)
        self.assertEqual(set(seen[:4]), {'a1','a2','b1','b2'})
        self.assertEqual(fixed_dose_batches(rows, 5, **options), batches)
        self.assertEqual(sum(len(ids) for _, ids in fixed_dose_batches(rows, 1, **options)), 4)
        with self.assertRaisesRegex(ValueError, 'eligible presentations'):
            fixed_dose_batches(rows, 9, **options)

    def test_validation_gate_never_substitutes_an_untrained_parent(self):
        def point(update, tactical, replay):
            return dict(update=update, tactical=dict(family_macro=tactical), replay=dict(cross_entropy=replay))
        parent = point(0, .3, .75)
        self.assertIsNone(select_candidate(parent,[point(1,.3,.70),point(2,.42,.78)],.02))
        earlier = point(2,.45,.76)
        self.assertEqual(select_candidate(parent,[point(1,.4,.74),earlier,point(3,.45,.76),point(4,.49,.80)],.02),earlier)

    @unittest.skipUnless(all(os.getenv(k) for k in ('TACTICAL_STAGE_SMOKE_REPLAY','TACTICAL_STAGE_SMOKE_PACK',
                                                    'TACTICAL_STAGE_SMOKE_PARENT')), 'requires converter and encoded tactical fixtures')
    def test_bounded_two_arm_checkpoint_round_trip(self):
        # The local converter test cache has an explicit prefix cohort. Only
        # this test substitutes its admission; production always verifies the full receipt.
        from patchwork_automaton.replay import train_hartford_native
        from patchwork_automaton.replay.tactical_stage import run
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        replay = Path(os.environ['TACTICAL_STAGE_SMOKE_REPLAY'])
        parent = Path(os.environ['TACTICAL_STAGE_SMOKE_PARENT'])
        validated = train_hartford_native.checked_dataset(replay, converter_smoke=True)
        with TemporaryDirectory() as tmp, mock.patch.object(train_hartford_native,'checked_dataset',return_value=validated):
            root = Path(tmp)
            opts = SimpleNamespace(replay=replay, tactical=Path(os.environ['TACTICAL_STAGE_SMOKE_PACK']),
                parent=parent, parent_sha256=digest(parent), output=root, updates=3, checkpoints=2,
                max_tactical_passes=2, max_parent_presentations=8, batch_size=8, tactical_batch_size=4,
                replay_validation_samples=20, learning_rate=1e-4, device='cpu', seed=42, reserve_gib=0,
                replay_ce_tolerance=.02, require_all_families=False)
            result = run(opts)
            self.assertIn(result['status'], ('selected', 'blocked'))
            self.assertEqual(result, run(opts))
            for arm in ('mixed','replay-only'):
                r = json.loads((root/arm/'result.json').read_text())
                self.assertEqual([row['update'] for row in r['history']], [2,3])
                self.assertTrue(r['critic_unchanged'])
                cp = root/arm/r['history'][-1]['model']
                self.assertEqual(digest(cp), r['history'][-1]['model_sha256'])
                self.assertIsNotNone(StandardPolicy.load(cp).model)
            if result['status'] == 'selected':
                self.assertEqual(digest(root/'selected/policy.keras'),result['winner']['model_sha256'])
            else:
                self.assertFalse((root/'selected').exists())

    @unittest.skipUnless(all(os.getenv(k) for k in ('TACTICAL_STAGE_SMOKE_REPLAY','TACTICAL_STAGE_SMOKE_PACK',
                                                    'TACTICAL_STAGE_SMOKE_PARENT')), 'requires converter and encoded tactical fixtures')
    def test_fixed_dose_actor_competes_from_the_registered_endpoint(self):
        from patchwork_automaton.replay import train_hartford_native
        from patchwork_automaton.replay.tactical_stage import run
        replay = Path(os.environ['TACTICAL_STAGE_SMOKE_REPLAY'])
        parent = Path(os.environ['TACTICAL_STAGE_SMOKE_PARENT'])
        packed = Path(os.environ['TACTICAL_STAGE_SMOKE_PACK'])
        manifest = json.loads(packed.read_bytes())
        rows = [json.loads(line) for shard in manifest['shards'] if shard['partition'] == 'training'
                for line in (packed.parent/shard['path']/'row-metadata.jsonl').read_text().splitlines()]
        parents = {f: {r['parent_id'] for r in rows if r['family'] == f} for f in manifest['families']}
        self.assertEqual(len(set(map(len, parents.values()))), 1, 'fixture must use balanced parent quotas')
        admitted = train_hartford_native.checked_dataset(replay, converter_smoke=True)
        with TemporaryDirectory() as tmp, mock.patch.object(train_hartford_native,'checked_dataset',return_value=admitted):
            root = Path(tmp)
            opts = SimpleNamespace(replay=replay, tactical=packed, parent=parent, parent_sha256=digest(parent), output=root,
                protocol='fixed-dose', updates=None, min_tactical_presentations=len(rows)+2,
                parents_per_routine=len(next(iter(parents.values()))), max_tactical_passes=2,
                max_parent_presentations=16, batch_size=8, tactical_batch_size=4, replay_validation_samples=20,
                learning_rate=1e-4, device='cpu', seed=42, reserve_gib=0, replay_ce_tolerance=.02,
                require_all_families=False, checkpoints=2)
            selected = run(opts)
            receipt = json.loads((root/'protocol.json').read_bytes())
            self.assertEqual(receipt['tactical_presentations'], opts.min_tactical_presentations)
            self.assertEqual(selected['winner']['update'], receipt['updates'])
            self.assertEqual(digest(root/'selected/policy.keras'), selected['winner']['model_sha256'])
            self.assertFalse((root/'replay-only').exists())
            self.assertEqual(run(opts), selected)
