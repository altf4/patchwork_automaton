"""Analytic complete-game GAE, endpoint identity and immutable training state."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
import numpy as np
from patchwork_automaton.neural.advantages import terminal_gae


class AdvantageTests(unittest.TestCase):
    def test_hand_computed_win_loss_draw_and_lambda_endpoints(self):
        values=np.array([.2,.4,.6],np.float32)
        for reward in (-1.,0.,1.):
            last=reward-float(values[2])
            middle=float(values[2]-values[1])+.95*last
            first=float(values[1]-values[0])+.95*middle
            np.testing.assert_allclose(terminal_gae(values,reward,lam=.95),[first,middle,last],rtol=1e-6,atol=1e-7)
            np.testing.assert_array_equal(terminal_gae(values,reward,lam=1),reward-values)
            np.testing.assert_allclose(terminal_gae(values,reward,lam=0),
                [values[1]-values[0],values[2]-values[1],reward-values[2]],atol=1e-7)
            np.testing.assert_array_equal(terminal_gae([.2],reward,lam=.95),np.array([reward-np.float32(.2)],np.float32))
        self.assertEqual(len(terminal_gae([],0.,lam=.95)),0)

    def test_nonfinite_invalid_shape_and_parameters_fail(self):
        for values,reward,lam in [([np.nan],1.,.95),([[.1]],1.,.95),([0.],2.,.95),
                ([0.],1.,np.nan),([0.],1.,-1),([0.],1.,1.1)]:
            with self.assertRaises(ValueError):terminal_gae(values,reward,lam=lam)

    def test_game_boundary_does_not_leak_and_terminal_bootstrap_is_zero(self):
        first=terminal_gae([.5,1.],0.,lam=.95)
        second=terminal_gae([-.2,-.3],-1.,lam=.95)
        np.testing.assert_allclose(first,[-.45,-1.],atol=1e-6)
        self.assertNotAlmostEqual(terminal_gae([.5,1.,-.2,-.3],-1.,lam=.95)[0],first[0])
        self.assertEqual(second[-1],np.float32(-.7))


class IntegrationTests(unittest.TestCase):
    def test_gae_lambda_one_reproduces_mc_update_and_rng_exactly(self):
        from test_compact_ppo import CompactPPOTests
        from examples import train_hartford_ppo as driver
        from patchwork_automaton.neural.experiment import make_trainer,save_checkpoint,load_checkpoint
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        config=CompactPPOTests().config()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model,mc=driver.initialize_random(config,device='cpu')
            save_checkpoint(root/'start',model,mc,dict(round=0,config=config),policy_type=StandardPolicy)
            model2,gae,_=load_checkpoint(root/'start',policy_type=StandardPolicy)
            gae.advantage_estimator='gae';gae.gae_lambda=1.
            rows=CompactPPOTests().files(root,model)
            trajectories=[t for g in rows for t in g['trajectories']]
            mc_result=mc.update_files(trajectories);gae_result=gae.update_files(trajectories)
            self.assertEqual(driver.training_state(model,mc),driver.training_state(model2,gae))
            for key in ('loss','policy_loss','value_loss','exact_kl','accepted_steps'):
                self.assertEqual(mc_result[key],gae_result[key])
            config.update(advantage_estimator='gae',gae_lambda=.95)
            # Save/reload actual GAE config, both optimizers and RNG.
            gae.gae_lambda=.95
            before=driver.training_state(model2,gae)
            save_checkpoint(root/'saved',model2,gae,dict(round=1,config=config),policy_type=StandardPolicy)
            restored,trainer,state=load_checkpoint(root/'saved',policy_type=StandardPolicy)
            self.assertEqual(driver.training_state(restored,trainer),before)
            self.assertEqual(trainer.advantage_estimator,'gae')
            self.assertEqual(trainer.gae_lambda,.95)
            result=trainer.update_files(trajectories)
            self.assertEqual(result['critic_target'],'terminal_outcome')
            self.assertEqual(result['advantage_estimator'],'gae')
            self.assertTrue(np.isfinite(result['loss']))
