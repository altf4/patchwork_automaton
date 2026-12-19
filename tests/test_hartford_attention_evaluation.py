"""Pinned Attention comparisons preserve identities, parents and completed handoffs."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.rl.hartford_evaluation import validate_row

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'docs/benchmarks/hartford-identity-attention-ab-2026-11-04/evaluate.py'
SPEC=importlib.util.spec_from_file_location('attention_endpoint',SCRIPT)
evaluation=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(evaluation)


def launch():
    panels={name:dict(values,games=10000,workers=48,runners=2,inference_processes=2,
        opponent_inference_processes=2,game_timeout=20,max_turns=50,max_decisions=6000,
        output='/tmp/attention-test/'+name,script=str(SCRIPT),guard='/tmp/attention-test/guard')
        for name,values in evaluation.COMPARISONS.items()}
    return dict(evaluations=panels,evaluation=panels['head-to-head'],guard='/tmp/attention-test/guard')


def outcome(game):
    return dict(game,trajectories=[],actions=None,status='win' if game['learner_seat']==0 else 'loss',
        winner_seat=game['learner_seat'],draw=False,learner_won=True)


class EndpointTests(unittest.TestCase):
    def test_exact_model_classes_and_attention_parameters_are_required(self):
        class Identity:
            input_format='sparse-identity-standard-v2'
            identity_width=16
            use_identity=True
            use_rules=False
        class Attention(Identity):
            attention_width=32
            attention_heads=2
            attention_seed=562611040
        class Foreign(Attention):
            pass
        modules={
            'patchwork_automaton.neural.compact_identity_model':SimpleNamespace(CompactIdentityActorCritic=Identity),
            'patchwork_automaton.neural.compact_attention_model':SimpleNamespace(CompactAttentionActorCritic=Attention),
        }
        with patch.dict(sys.modules,modules):
            evaluation.validate_model(Identity(),'control')
            evaluation.validate_model(Identity(),'parent')
            evaluation.validate_model(Attention(),'attention')
            for model,role in [(Identity(),'attention'),(Attention(),'control'),(Foreign(),'attention'),(Identity(),'foreign')]:
                with self.subTest(role=role),self.assertRaises(ValueError):evaluation.validate_model(model,role)
            changed=Attention();changed.attention_heads=4
            with self.assertRaises(ValueError):evaluation.validate_model(changed,'attention')

    def test_three_disjoint_balanced_schedules_and_exact_model_versions(self):
        all_ids=set();all_seeds=set()
        for name,raw in evaluation.COMPARISONS.items():
            config=evaluation.protocol(launch(),name)
            planned=evaluation.schedule(config,HARTFORD_DECKS,'a'*64)
            ids={r['index'] for r in planned};seeds={r['seed'] for r in planned}
            self.assertEqual(ids,set(range(raw['game_index_base'],raw['game_index_base']+10000)))
            self.assertEqual(seeds,set(range(raw['seed'],raw['seed']+10000)))
            self.assertFalse(ids & all_ids);self.assertFalse(seeds & all_seeds)
            all_ids.update(ids);all_seeds.update(seeds)
            balance=Counter((r['learner_deck'],r['opponent_deck'],r['learner_seat'],r['starting_player']) for r in planned)
            self.assertEqual(len(balance),400);self.assertEqual(set(balance.values()),{25})
            self.assertEqual({r['behavior_version'] for r in planned},{200})
            self.assertEqual({r['opponent_version'] for r in planned},{150 if raw['opponent']=='parent' else 200})
            validate_row(outcome(planned[0]),planned[0],checkpoint_round=200)
        self.assertEqual(len(all_ids),30000);self.assertEqual(len(all_seeds),30000)

    def test_protocol_rejects_changed_other_panel_alias_and_duplicate_output(self):
        for field,value in [('seed',1),('games',20000),('opponent','control'),('game_index_base',0),('game_timeout',60)]:
            bad=launch();bad['evaluations']['attention-vs-parent'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):evaluation.protocol(bad)
        bad=launch();bad['evaluations'].pop('control-vs-parent')
        with self.assertRaises(ValueError):evaluation.protocol(bad)
        bad=launch();bad['evaluation']=dict(bad['evaluation'],seed=1)
        with self.assertRaises(ValueError):evaluation.protocol(bad)
        bad=launch();bad['evaluations']['attention-vs-parent']['output']=bad['evaluation']['output']
        with self.assertRaises(ValueError):evaluation.protocol(bad)

    def test_handoff_reuse_validates_checksum_schedule_and_publication(self):
        config=evaluation.protocol(launch(),'attention-vs-parent')
        planned=evaluation.schedule(config,HARTFORD_DECKS,'b'*64)[:2]
        row=outcome(planned[0]);index=row['index']
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'handoffs').mkdir();(root/'games').mkdir()
            envelope=dict(row=row,sha256=evaluation.value_sha(row));path=root/'handoffs'/f'game-{index}.json'
            path.write_text(json.dumps(envelope))
            self.assertEqual(evaluation.load_handoffs(root,planned),{index:row})
            (root/'games'/path.name).write_text(json.dumps(envelope))
            rows=evaluation.load_results(root,planned);evaluation.verify_handoffs(root,planned,rows)
            changed=dict(row,seed=row['seed']+1)
            path.write_text(json.dumps(dict(row=changed,sha256=evaluation.value_sha(changed))))
            with self.assertRaises(ValueError):evaluation.load_handoffs(root,planned)
            path.write_text(json.dumps(dict(row=row,sha256='wrong')))
            with self.assertRaises(ValueError):evaluation.load_handoffs(root,planned)
            (root/'failures').mkdir();(root/'failures'/'attempt.json').write_text('{}')
            with self.assertRaises(ValueError):evaluation.load_results(root,planned)

    def test_actual_worker_telemetry_survives_handoff_verification_without_rewriting(self):
        from patchwork_automaton.rl import standard_selfplay_processes as collector
        config=evaluation.protocol(launch(),'control-vs-parent')
        planned=evaluation.schedule(config,HARTFORD_DECKS,'b'*64)[:1]
        game=planned[0]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'handoffs').mkdir();(root/'games').mkdir()
            handoff_path=root/'handoffs'/f"game-{game['index']}.json"
            learner=SimpleNamespace(wait_seconds=0.,requests=0)
            opponent=SimpleNamespace(wait_seconds=0.,requests=0)
            def complete_game(**options):
                row=dict(outcome(options['game']),decisions=31,actions={'p0:pass':5},
                    game_inference_seconds=.25,game_inference_requests=8,
                    opponent_game_inference_seconds=.5,opponent_game_inference_requests=13)
                handoff_path.write_text(json.dumps(dict(row=row,sha256=evaluation.value_sha(row))))
                return row
            with patch.multiple(collector,_learner_model=object(),_opponent_model=object(),
                    _learner_batcher=learner,_opponent_batcher=opponent,create=True), \
                    patch('patchwork_automaton.rl.standard_ppo.play_ppo_game',side_effect=complete_game):
                returned=collector._run_game(dict(game_runner='standard_ppo',game=game,seed=game['seed'],
                    index=game['index'],version=200,opponent_version=150))
            published=dict(returned,actions=None)
            published_path=root/'games'/handoff_path.name
            published_path.write_text(json.dumps(dict(row=published,sha256=evaluation.value_sha(published))))
            original_bytes=published_path.read_bytes();handoff_bytes=handoff_path.read_bytes()
            rows=evaluation.load_results(root,planned)
            evaluation.verify_handoffs(root,planned,rows)
            handoff=evaluation.load_handoffs(root,planned)[game['index']]
            self.assertEqual(set(published)-set(handoff),evaluation.COLLECTOR_TELEMETRY)
            self.assertEqual(published_path.read_bytes(),original_bytes)
            self.assertEqual(handoff_path.read_bytes(),handoff_bytes)
            self.assertEqual(rows[game['index']]['worker_pid'],returned['worker_pid'])
            evaluation.validate_handoff_publication(handoff,handoff)  # Recovered result: no fabricated telemetry.

    def test_handoff_comparison_rejects_changed_outcomes_unknown_fields_and_invalid_telemetry(self):
        handoff=dict(index=10001,seed=522611040001,decisions=31,winner_seat=0,
            learner_won=True,game_inference_seconds=.25,game_inference_requests=8)
        telemetry=dict(worker_pid=123,worker_cpu_seconds=.01,worker_inference_seconds=.25,
            worker_inference_requests=8,opponent_inference_seconds=.5,opponent_inference_requests=13)
        valid=dict(handoff,**telemetry)
        evaluation.validate_handoff_publication(valid,handoff)
        variants=[dict(valid,decisions=30),dict(valid,seed=1),dict(valid,winner_seat=1),
            dict(valid,learner_won=False),dict(valid,unexpected_field='must not be dropped'),
            dict(valid,worker_pid=0),dict(valid,worker_pid=True),dict(valid,worker_inference_requests=-1),
            dict(valid,opponent_inference_requests=1.5),dict(valid,worker_cpu_seconds=float('nan')),
            dict(valid,worker_cpu_seconds=float('inf')),dict(valid,opponent_inference_seconds=-1.),
            dict(valid,worker_inference_seconds=.3),dict(valid,worker_inference_requests=9)]
        missing_outcome=dict(valid);missing_outcome.pop('decisions');variants.append(missing_outcome)
        incomplete_telemetry=dict(valid);incomplete_telemetry.pop('worker_pid');variants.append(incomplete_telemetry)
        for changed in variants:
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                evaluation.validate_handoff_publication(changed,handoff)

    def test_manifest_pins_each_training_outcome_file_after_training_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config=launch();config['project']=str(root);config['source_hashes']={}
            def write(path,value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value));return evaluation.sha(path)
            engine={}
            for name in ('direct.so','rustmage.so','build.json'):
                path=root/name;engine[str(path)]=write(path,{'name':name})
            config.update(engine_files=engine,environment={'RUSTMAGE_LIBRARY':str(root/'rustmage.so')},
                engine={'library':str(root/'direct.so'),'library_sha256':engine[str(root/'direct.so')],
                        'build_manifest':str(root/'build.json')})
            parent=root/'parent';parent_pins={name:write(parent/name,{'name':name})
                for name in ('policy.keras','policy.manifest.json','state.json')}
            fork=dict(parent_checkpoint=str(parent),parent_hashes=parent_pins)
            config['parent_policy_sha256']=parent_pins['policy.keras']
            config['preserved_files']={str(parent/name):digest for name,digest in parent_pins.items()}
            config['arms']={};audit=dict(passed=True,games=100000,arms={})
            for arm in ('control','attention'):
                output=root/arm;checkpoints={};rounds=[]
                for number in range(51):
                    checkpoint=output/'checkpoints'/f'round-{number:04d}'
                    checkpoints[str(number)]={name:write(checkpoint/name,{'arm':arm,'number':number,'name':name})
                        for name in ('policy.keras','policy.manifest.json')}
                    if number:
                        games=output/'rounds'/f'round-{number}.json'
                        rounds.append(dict(games_file=str(games),games_sha256=write(games,[{'round':number}])))
                report=dict(status='complete',completed_games=50000,rounds=rounds,evaluation_games=0,
                    evaluations=[],config={'skip_evaluations':True, 'architecture':evaluation.ARCHITECTURES[arm], 'fork':fork},checkpoints=checkpoints)
                write(output/'report.json',report)
                for filename in ('manifest.json','progress.json','checkpoints/latest.json'):write(output/filename,{})
                config['arms'][arm]=dict(output=str(output),config=report['config'])
                audit['arms'][arm]=dict(passed=True,games=50000,checkpoints=51,evaluation_games=0,
                    partitions={'training':40000,'validation':10000},output=str(output),
                    final_policy_sha256=checkpoints['50']['policy.keras'])
            for arm,filename in [('control','fork-provenance.json'),('attention','attention-transfer.json')]:
                transfer=root/arm/filename
                audit['arms'][arm]['initial_transfer']=dict(record=str(transfer),record_sha256=write(transfer,{'verified':True}))
            conversion_pins={}
            for version in ('1025','1050','1075'):
                path=root/'attention/attention-opponents'/(version+'.json')
                conversion_pins[str(path)]=write(path,{'version':version})
            audit['arms']['attention']['opponent_conversions']=dict(files=conversion_pins,original_identity_functions_preserved=True)
            audit_path=root/'training-audit.json';write(audit_path,audit);config['training_audit']=str(audit_path)
            manifest=evaluation.input_manifest(config,'attention-vs-parent')
            outcome_file=root/'control/rounds/round-1.json'
            self.assertIn(str(outcome_file),manifest['files'])
            outcome_file.write_text('changed outcomes')
            with self.assertRaisesRegex(ValueError,'Pinned artifact changed'):
                evaluation.verify_files(manifest['files'])

    def test_both_training_audits_are_required_before_parent_evaluation(self):
        config=launch();config['arms']={name:dict(output='/tmp/'+name) for name in ('control','attention')}
        models={name:dict(sha256=name*8) for name in ('control','attention')}
        valid=dict(passed=True,games=100000,arms={name:dict(passed=True,games=50000,checkpoints=51,
            partitions={'training':40000,'validation':10000},evaluation_games=0,output='/tmp/'+name,
            final_policy_sha256=models[name]['sha256']) for name in ('control','attention')})
        evaluation.validate_training_audit(valid,config,models)
        for change in ('missing','games','model','partitions'):
            bad=deepcopy(valid)
            if change=='missing':bad['arms'].pop('attention')
            if change=='games':bad['arms']['attention']['games']=49000
            if change=='model':bad['arms']['attention']['final_policy_sha256']='foreign'
            if change=='partitions':bad['arms']['attention']['partitions']={'training':50000,'validation':0}
            with self.subTest(change=change),self.assertRaises(ValueError):evaluation.validate_training_audit(bad,config,models)
