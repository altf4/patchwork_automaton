import importlib.util
from contextlib import nullcontext, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SPEC=importlib.util.spec_from_file_location('counterfactual_learn',Path(__file__).with_name('learn.py'))
learn=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(learn)


class TargetMathTests(unittest.TestCase):
    def test_simplex_and_constant_q_anchor(self):
        rng=np.random.default_rng(2)
        for n in (2,3,4):
            for _ in range(30):
                p=rng.dirichlet(np.ones(n));q=rng.random(n)
                normalized,t=learn.linear_target(p,q)
                self.assertTrue(np.all(t>=0));self.assertAlmostEqual(t.sum(),1.,places=12)
                np.testing.assert_allclose(learn.linear_target(p,np.full(n,.4))[1],normalized,atol=1e-15)

    def test_conditional_hidden_world_expectation_commutes(self):
        p=np.array([.2,.3,.5]);q1=np.array([0.,.7,1.]);q2=np.array([.8,.4,.1]);w=.37
        t1=learn.linear_target(p,q1)[1];t2=learn.linear_target(p,q2)[1]
        np.testing.assert_allclose(w*t1+(1-w)*t2,learn.linear_target(p,w*q1+(1-w)*q2)[1],atol=1e-15)

    def test_expected_gain_is_parent_weighted_action_variance(self):
        p=np.array([.1,.2,.3,.4]);q=np.array([0.,.25,.5,1.]);_,t=learn.linear_target(p,q)
        self.assertAlmostEqual(np.dot(t-p,q),np.dot(p,(q-np.dot(p,q))**2),places=14)

    def test_gradient_identity_with_independent_finite_difference(self):
        z=np.array([-.7,.2,1.1]);p=np.exp(z)/np.exp(z).sum();q=np.array([.1,.8,.4]);_,target=learn.linear_target(p,q)
        def utility(logits):
            prob=np.exp(logits)/np.exp(logits).sum();return -np.dot(prob,q)
        eps=1e-5;fd=np.array([(utility(z+np.eye(3)[i]*eps)-utility(z-np.eye(3)[i]*eps))/(2*eps) for i in range(3)])
        np.testing.assert_allclose(p-target,fd,atol=2e-10,rtol=1e-8)

    def test_action_permutation_and_translation_invariance(self):
        p=np.array([.1,.3,.6]);q=np.array([.1,.4,.7]);perm=[2,0,1]
        np.testing.assert_allclose(learn.linear_target(p[perm],q[perm])[1],learn.linear_target(p,q)[1][perm])
        np.testing.assert_allclose(learn.linear_target(p,q+.1)[1],learn.linear_target(p,q)[1])

    def test_invalid_inputs_rejected(self):
        for p,q in [([.2,.3],[0.,1.]),([1.1,-.1],[0.,1.]),([.5,.5],[-.01,.2]),([.5,.5],[.1,1.01]),([.5,.5],[np.nan,.2]),([1.],[.5])]:
            with self.assertRaises(ValueError):learn.linear_target(p,q)
        with self.assertRaises(ValueError):learn.linear_target([.5,.5],[0.,1.],eta=.5)

    def test_independent_bank_covariance_not_best_action_score(self):
        p=np.array([.25,.75]);qd=np.array([1.,0.]);qv=np.array([0.,1.]);_,t=learn.linear_target(p,qd)
        self.assertLess(np.dot(t-p,qv),0.)
        self.assertAlmostEqual(np.dot(t-p,qv),np.dot(p,(qd-np.dot(p,qd))*(qv-np.dot(p,qv))))

    def test_bootstrap_root_units_and_reproducibility(self):
        values=np.array([-.2,.1,.2,.4]);a=learn.paired_interval(values,842611060000);b=learn.paired_interval(values,842611060000)
        self.assertEqual(a,b);self.assertEqual(a['root_games'],4);self.assertAlmostEqual(a['mean'],values.mean())
        self.assertLessEqual(a['ci95'][0],a['mean']);self.assertGreaterEqual(a['ci95'][1],a['mean'])

    def test_gradient_parity_admits_null_and_bounds_near_zero_error(self):
        null=learn.gradient_parity([np.zeros(4)],[np.zeros(4)])
        self.assertTrue(null['passed']);self.assertEqual(null['regime'],'absolute_floor')
        self.assertTrue(learn.gradient_parity([np.array([2e-8,0.])],[np.zeros(2)])['passed'])
        self.assertFalse(learn.gradient_parity([np.ones(4)*1.1e-6],[np.zeros(4)])['passed'])
        self.assertFalse(learn.gradient_parity([np.array([3e-6])],[np.zeros(1)])['passed'])
        self.assertTrue(learn.gradient_parity([np.ones(4)],[np.ones(4)+1e-7])['passed'])
        with self.assertRaises(ValueError):learn.gradient_parity([np.array([np.nan])],[np.zeros(1)])


class BankTests(unittest.TestCase):
    def root(self,base,root_id='root-0000'):
        root=dict(root_id=root_id,index=0,root_json_sha256='root-digest',actions=[{'kind':'Pass'},{'kind':'Attack'}],outcomes={'discovery':[]},outcome_sha256={})
        for a in range(2):
            for rep in range(16):
                path=base/f'a{a}-r{rep}.json';row=dict(root_id=root_id,bank='discovery',action_index=a,replicate=rep,
                    policy_seeds=[822611060000+rep*10,822611060001+rep*10],root_json_sha256='root-digest',
                    action_sha256=__import__('hashlib').sha256(learn.canonical(root['actions'][a]).encode()).hexdigest(),
                    status='draw',score=.5,reason='turn_limit',adjudicated=True)
                path.write_text(json.dumps(row));root['outcomes']['discovery'].append(str(path));root['outcome_sha256'][str(path)]=learn.sha(path)
        return root

    def test_complete_bank_preserves_adjudicated_draws(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.root(Path(d));access={};scores,rows,seeds=learn.load_bank(root,'discovery',access)
            self.assertEqual(scores.shape,(2,16));self.assertTrue((scores==.5).all());self.assertEqual(len(rows),32);self.assertEqual(len(seeds),16);self.assertEqual(len(access),32)

    def test_missing_changed_duplicate_and_unmatched_streams_rejected(self):
        for fault in ('missing','changed','duplicate','seed','action','root','reason','adjudication'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as d:
                root=self.root(Path(d));paths=root['outcomes']['discovery']
                if fault=='missing':paths.pop()
                elif fault=='duplicate':paths[-1]=paths[0]
                else:
                    path=Path(paths[-1]);row=json.loads(path.read_text())
                    if fault=='changed':row['score']=0.
                    elif fault=='seed':row['policy_seeds']=[999,1000]
                    elif fault=='action':row['action_sha256']='other-action'
                    elif fault=='root':row['root_json_sha256']='other-root'
                    elif fault=='reason':row['reason']='unknown'
                    else:row['adjudicated']=False
                    path.write_text(json.dumps(row))
                    if fault!='changed':root['outcome_sha256'][str(path)]=learn.sha(path)
                with self.assertRaises(ValueError):learn.load_bank(root,'discovery',{})

    def test_action_adjudication_denominators(self):
        rows=[dict(action_index=0,adjudicated=False,reason='terminal'),dict(action_index=1,adjudicated=True,reason='turn_limit'),dict(action_index=1,adjudicated=True,reason='wall_clock_timeout')]
        counts=learn.action_adjudications([{'kind':'Pass'},{'kind':'Attack'}],rows)
        self.assertEqual(counts[0]['outcomes'],1);self.assertEqual(counts[0]['adjudicated'],0)
        self.assertEqual(counts[1]['outcomes'],2);self.assertEqual(counts[1]['adjudicated'],2)
        self.assertEqual(counts[1]['reasons']['wall_clock_timeout'],1)


class PhaseIsolationTests(unittest.TestCase):
    def test_prepare_does_not_open_validation_or_holdout_records(self):
        class Builder:
            def __init__(self,max_bytes):self.count=0
            def append(self,record):self.count+=1
            def finish(self):return dict(action=np.zeros(self.count,np.int32),action_splits=np.arange(0,self.count*2+1,2,dtype=np.int32))
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);parent=base/'parent';parent.mkdir()
            state=dict(trainer_rng_state=np.random.default_rng(123).bit_generator.state)
            (parent/'state.json').write_text(json.dumps(state))
            roots=[];expected=[]
            for split in ('training','validation'):
                for i in range(100):
                    actions=[{'kind':'Pass'},{'kind':'Attack'}];selected=i<60
                    row=dict(root_id=f'{split}-{i}',partition=split,status='selected' if selected else 'no_root',pair_index=i,
                        learner_deck=f'deck{i%10}',opponent_deck=f'deck{i//10}',pi0=[.4,.6],actions=actions,
                        action_sha256=__import__('hashlib').sha256(learn.canonical(actions).encode()).hexdigest())
                    if selected:
                        path=base/f'{split}-{i}.json';path.write_text(json.dumps({'root_id':row['root_id']}));row.update(root_json_path=str(path),root_json_sha256=learn.sha(path))
                        if split=='training':expected.append(row['root_id'])
                    roots.append(row)
            dataset=base/'dataset.json';dataset.write_text(json.dumps({'roots':roots}))
            accesses=[]
            def bank(row,name,access):
                self.assertEqual(row['partition'],'training');self.assertEqual(name,'discovery');accesses.append(('bank',row['root_id']))
                return np.array([[1.]*16,[0.]*16]),[],set()
            def record(row,access):
                self.assertEqual(row['partition'],'training');accesses.append(('record',row['root_id']));return None
            out=base/'learning';out.mkdir()
            with patch.dict(sys.modules,{'patchwork_automaton.neural.compact_identity':SimpleNamespace(PackedBuilder=Builder)}),patch.object(learn,'load_bank',side_effect=bank),patch.object(learn,'record',side_effect=record):
                learn.prepare(dict(dataset=str(dataset),parent_checkpoint=str(parent)),out)
            prepared=learn.read(out/'preparation.json');self.assertTrue(prepared['sufficient_coverage'])
            self.assertEqual([x[1] for x in accesses if x[0]=='bank'],expected)
            self.assertEqual([x[1] for x in accesses if x[0]=='record'],expected)
            first=np.load(prepared['orders_path']);rng=np.random.default_rng();rng.bit_generator.state=state['trainer_rng_state']
            np.testing.assert_array_equal(first,np.array([rng.permutation(60) for _ in range(20)]))
            self.assertFalse(any('validation-' in key for key in prepared['input_hashes']))

    def test_insufficient_coverage_skips_fit_without_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'preparation.json').write_text(json.dumps({'sufficient_coverage':False}))
            with patch.object(learn,'restore',side_effect=AssertionError('must not restore/update')):
                learn.fit({},root,'counterfactual')
            result=learn.read(root/'branches/counterfactual/fit.json')
            self.assertEqual(result['status'],'skipped_insufficient_coverage');self.assertEqual(result['production_updates'],0)


class AnalysisPublicationTests(unittest.TestCase):
    def test_strict_preflight_rejects_bad_types_and_nonfinite_without_artifacts(self):
        bad_values=(np.int64(3),np.array([1,2]),object(),float('nan'),float('inf'),np.float64('nan'))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for index,value in enumerate(bad_values):
                destination=root/str(index)/'result.json'
                with self.subTest(value=type(value).__name__),self.assertRaises((TypeError,ValueError)):
                    learn.write(destination,{'roots':[{'metric':value}]})
                self.assertFalse(destination.parent.exists())

    def test_atomic_publication_exposes_only_complete_json_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination=Path(temporary)/'result.json';value={'roots':[{'count':3}],'finite':.25}
            original_link=learn.os.link
            def inspect_then_publish(source,target):
                self.assertFalse(destination.exists())
                self.assertEqual(json.loads(Path(source).read_text()),value)
                original_link(source,target)
            with patch.object(learn.os,'link',side_effect=inspect_then_publish):learn.write(destination,value)
            before=destination.read_bytes()
            with self.assertRaises(FileExistsError):learn.write(destination,{'replacement':True})
            self.assertEqual(destination.read_bytes(),before)
            self.assertEqual(list(Path(temporary).iterdir()),[destination])

    def test_publication_failure_leaves_no_partial_result_or_temporary(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination=Path(temporary)/'result.json'
            with patch.object(learn.os,'link',side_effect=OSError('injected publication failure')):
                with self.assertRaises(OSError):learn.write(destination,{'valid':[1,2,3]})
            self.assertFalse(destination.exists());self.assertEqual(list(Path(temporary).iterdir()),[])

    def test_result_destination_is_analysis_only_before_any_input_or_output_access(self):
        for phase in ('prepare','fit'):
            with self.subTest(phase=phase),patch.object(sys,'argv',['learn.py','--spec','missing.json','--output','unused',
                    '--phase',phase,'--result-output','other.json']),patch.object(learn,'read',side_effect=AssertionError('must not read')):
                with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as caught:learn.main()
                self.assertEqual(caught.exception.code,2)

    def test_actual_analyze_numpy_gap_counts_publish_separately_without_changing_completed_inputs(self):
        class Builder:
            def __init__(self,**kwargs):self.count=0
            def append(self,record):self.count+=1
            def finish(self):return {'count':self.count}
        class Policy:
            @staticmethod
            def load(path):return SimpleNamespace(model=Path(path).stem.rsplit('-',1))
        modules={
            'tensorflow':SimpleNamespace(),
            'patchwork_automaton.neural.devices':SimpleNamespace(configure_runtime=lambda *a,**k:None,device_scope=lambda *a,**k:nullcontext()),
            'patchwork_automaton.neural.compact_identity':SimpleNamespace(PackedBuilder=Builder),
            'patchwork_automaton.neural.compact_identity_model':SimpleNamespace(TensorStore=lambda arrays:arrays),
            'patchwork_automaton.neural.standard_policy':SimpleNamespace(StandardPolicy=Policy),
        }
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);output=base/'original-learning';output.mkdir()
            # Preserve the observed failure mode: an existing incomplete JSON
            # result beside completed fit records may never be replaced.
            partial=output/'result.json';partial.write_text('{"roots": [')
            roots=[]
            for si,split in enumerate(('training','validation')):
                for index in range(100):
                    actions=[{'kind':'Pass'},{'kind':'Attack'},{'kind':'AnnounceCast'}]
                    row=dict(root_id=f'root-{si*100+index:04d}',partition=split,pair_index=index,seed=802611060000+si*100+index,
                        learner_deck=f'deck-{index%10}',opponent_deck=f'deck-{index//10}',status='selected' if index<(94,96)[si] else 'no_root',
                        actions=actions,pi0=[.2,.3,.5],action_sha256=__import__('hashlib').sha256(learn.canonical(actions).encode()).hexdigest())
                    if row['status']=='selected':
                        path=base/(row['root_id']+'.json');path.write_text(json.dumps(row));row.update(root_json_path=str(path),root_json_sha256=learn.sha(path))
                    roots.append(row)
            dataset=base/'dataset.json';dataset.write_text(json.dumps({'roots':roots}))
            (output/'preparation.json').write_text(json.dumps({'dataset_sha256':learn.sha(dataset)}))
            initial=dict(model_sha256='model',actor_adam_sha256='actor',critic_adam_sha256='critic',rng_state={'state':'original'},actor_iterations=100,critic_iterations=200)
            for name in learn.BRANCHES:
                branch=output/'branches'/name;branch.mkdir(parents=True);checkpoints=[]
                for epoch in learn.CHECKPOINT_EPOCHS:
                    path=branch/f'{name}-{epoch}.keras';path.write_bytes(b'unchanged synthetic model input')
                    checkpoints.append(dict(epoch=epoch,path=str(path),sha256=learn.sha(path),manifest_path=str(path),manifest_sha256=learn.sha(path),
                        training_probabilities_path=str(path),training_probabilities_sha256=learn.sha(path)))
                (branch/'fit.json').write_text(json.dumps(dict(passed=True,opened_validation_outcomes=False,opened_heldout_root_records=False,
                    epochs=20,batch_size=32,critic_exact=True,final_artifacts={},checkpoints=checkpoints,initial_proof=initial,
                    actor_steps=60,actor_iterations=160,critic_iterations=200)))
            def bank(root,name,accessed):
                # Genuine NumPy means/comparisons: one non-tied pair and two
                # tied pairs, the exact scalar-producing path that failed.
                scores=np.array([[1.]*16,[0.]*16,[0. if name=='discovery' else 1.]*16])
                rows=[dict(action_index=i,reason='terminal',adjudicated=False) for i in range(3) for _ in range(16)]
                return scores,rows,{name}
            def predict(model,store,count):
                branch,epoch=model;p=np.array([.2,.3,.5])
                if branch=='counterfactual':p=p+int(epoch)/20*np.array([.04,-.04,0.])
                return [p.copy() for _ in range(count)]
            pins={str(p):learn.sha(p) for p in base.rglob('*') if p.is_file()}
            spec=dict(dataset=str(dataset),bootstrap_seed=842611060000,bootstrap_resamples=4000,protected_files=pins)
            result_path=base/'separate-analysis'/'result.json'
            with patch.dict(sys.modules,modules),patch.object(learn,'load_bank',side_effect=bank),patch.object(learn,'record',return_value=None),patch.object(learn,'predict',side_effect=predict):
                learn.analyze(spec,output,result_path)
            result=learn.read(result_path)
            self.assertEqual(result['status'],'complete');self.assertEqual(len(result['roots']),190)
            for row in result['roots']:
                self.assertIs(type(row['action_gap_non_tied_pairs']),int);self.assertEqual(row['action_gap_non_tied_pairs'],1)
                self.assertIs(type(row['action_gap_tied_pairs']),int);self.assertEqual(row['action_gap_tied_pairs'],2)
                self.assertAlmostEqual(row['target_validation_gain'],.06)
            self.assertEqual(result['summaries']['training']['gap_sign_denominators']['non_tied_pairs'],94)
            self.assertEqual(result['summaries']['validation']['gap_sign_denominators']['tied_pairs'],192)
            learn.verify(pins)
            with self.assertRaises(FileExistsError):learn.analyze(spec,output)
            with self.assertRaises(FileExistsError):learn.analyze(spec,output,result_path)


if __name__=='__main__':unittest.main()
