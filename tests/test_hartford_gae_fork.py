"""Only the completed diverse parent may seed the matched GAE experiment."""
from copy import deepcopy
import json
import shutil
import unittest
import test_hartford_ab_fork as fork_fixtures
from examples import train_hartford_ppo as driver


class GAEForkTests(unittest.TestCase):
    def setUp(self):
        fixture=fork_fixtures.ForkTests();fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root=fixture.root
        self.parent=self.root/'diverse/checkpoints/round-0050'
        shutil.copytree(fixture.parent,self.parent)
        state=json.loads((self.parent/'state.json').read_text())
        config=state['config']
        opponents={}
        for n in (25,50,75):
            path=fixture.parent.parent/f'round-{n:04d}'
            opponents[str(1000+n)]=dict(path=str(path),hashes=driver.checkpoint_hashes(path),parent_checkpoint=n)
        config.update(rounds=50,seed=422611030000,opponent_recipe='diverse',fork=dict(external_opponents=opponents))
        state.update(round=50,config=config)
        driver.atomic_json(self.parent/'state.json',state)
        driver.atomic_json(self.parent.parent.parent/'report.json',dict(status='complete',completed_games=50000,
            lineage_checkpoint=150,total_exposure_games=350000,evaluation_games=0,evaluations={},
            rounds=[dict(round=n) for n in range(1,51)],checkpoints={'50':driver.checkpoint_hashes(self.parent)}))

    def args(self,estimator,profile='gae-ab-v1'):
        return driver.parser().parse_args(['--architecture','compact-identity','--fork-from',str(self.parent),
            '--fork-from-sha256',driver.checkpoint_bundle_sha256(self.parent),'--continuation-profile',profile,
            '--advantage-estimator',estimator,'--rounds','50','--skip-evaluations','--seed','472611030000',
            '--eval-seed','982611030000','--output',str(self.root/estimator)])

    def test_matched_configs_schedules_and_exact_full_state_inheritance(self):
        configs=[]
        for estimator in ('monte-carlo','gae'):
            args=self.args(estimator);config=driver.configuration(args);configs.append(config)
            args.output.mkdir()
            driver.atomic_json(args.output/'manifest.json',dict(config=config))
            report=driver.prepare_fork_checkpoint(args.output,config)
            state=json.loads((args.output/'checkpoints/round-0000/state.json').read_text())
            self.assertEqual(state['lineage_checkpoint'],150)
            self.assertEqual(report['parent_total_exposure_games'],350000)
            for key in ('optimizer_steps','critic_optimizer_steps','trainer_rng_state'):
                self.assertEqual(state[key],json.loads((self.parent/'state.json').read_text())[key])
            args.resume=True;args.advantage_estimator=None
            self.assertEqual(driver.configuration(args),config)
        first,second=map(deepcopy,configs)
        first.pop('advantage_estimator');second.pop('advantage_estimator')
        self.assertEqual(first,second)
        for number in range(1,51):
            self.assertEqual(driver.planned_training(configs[0],number),driver.planned_training(configs[1],number))

    def test_gae99_profile_changes_only_profile_identity_and_fixed_lambda(self):
        configs=[]
        for estimator in ('monte-carlo','gae'):
            old=driver.configuration(self.args(estimator))
            args=self.args(estimator,'gae99-ab-v1')
            current=driver.configuration(args);configs.append(current)
            expected=deepcopy(old)
            expected.update(experiment='hartford-identity-gae99-ab-v1',
                continuation_profile='gae99-ab-v1',gae_lambda=.99)
            self.assertEqual(current,expected)
            self.assertEqual(old['gae_lambda'],.95)
            self.assertEqual(current['critic_target'],'terminal_outcome')
            args.output.mkdir()
            driver.atomic_json(args.output/'manifest.json',dict(config=current))
            driver.prepare_fork_checkpoint(args.output,current)
            child=args.output/'checkpoints/round-0000'
            for name,digest in driver.checkpoint_hashes(self.parent).items():
                if name!='state.json':self.assertEqual(driver.sha256(child/name),digest)
            state=json.loads((child/'state.json').read_text())
            parent=json.loads((self.parent/'state.json').read_text())
            for key in ('optimizer_steps','critic_optimizer_steps','trainer_rng_state'):
                self.assertEqual(state[key],parent[key])
            args.resume=True;args.advantage_estimator=None
            self.assertEqual(driver.configuration(args),current)
        first,second=map(deepcopy,configs)
        first.pop('advantage_estimator');second.pop('advantage_estimator')
        self.assertEqual(first,second)
        for number in range(1,51):
            self.assertEqual(driver.planned_training(configs[0],number),driver.planned_training(configs[1],number))

    def test_resume_rejects_profile_lambda_and_estimator_changes(self):
        for profile in ('gae-ab-v1','gae99-ab-v1'):
            args=self.args('gae',profile);args.output=self.root/profile
            config=driver.configuration(args)
            args.output.mkdir();driver.atomic_json(args.output/'manifest.json',dict(config=config))
            args.resume=True
            changed=deepcopy(args)
            changed.continuation_profile='gae99-ab-v1' if profile=='gae-ab-v1' else 'gae-ab-v1'
            with self.assertRaisesRegex(ValueError,'saved continuation profile'):
                driver.configuration(changed)
            changed=deepcopy(args);changed.advantage_estimator='monte-carlo'
            with self.assertRaisesRegex(ValueError,'saved advantage estimator'):
                driver.configuration(changed)
            for key,value in [('gae_lambda',.9),('advantage_gamma',.9),('critic_target','lambda_return')]:
                changed=deepcopy(config);changed[key]=value
                driver.atomic_json(args.output/'manifest.json',dict(config=changed))
                with self.assertRaisesRegex(ValueError,'credit assignment'):
                    driver.configuration(args)
            driver.atomic_json(args.output/'manifest.json',dict(config=config))
            self.assertEqual(driver.configuration(args),config)

    def test_refuses_changed_protocol_or_parent_and_prior_seeds(self):
        for key,value in [('rounds',100),('opponent_recipe','current'),('game_timeout',60),
                          ('seed',422611030000),('skip_evaluations',False)]:
            args=self.args('gae');setattr(args,key,value)
            with self.assertRaises(ValueError):driver.configuration(args)
        path=self.parent.parent.parent/'report.json'
        report=json.loads(path.read_text());report['status']='running';driver.atomic_json(path,report)
        with self.assertRaisesRegex(ValueError,'completed diverse'):driver.configuration(self.args('gae'))
