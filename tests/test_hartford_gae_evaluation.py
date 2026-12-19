"""Pinned 10K GAE endpoint has fresh identities and balanced lineage-200 games."""
from collections import Counter
import importlib.util
from pathlib import Path
import unittest
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.rl.hartford_evaluation import validate_row

SCRIPT=Path(__file__).resolve().parents[1]/'docs/benchmarks/hartford-identity-gae-ab-2026-11-03/evaluate.py'
SPEC=importlib.util.spec_from_file_location('gae_endpoint',SCRIPT)
evaluation=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(evaluation)


class EndpointTests(unittest.TestCase):
    def test_exact_fresh_balanced_schedules_and_lineage(self):
        raw=dict(seed=482611030000,games=10000,workers=48,runners=2,inference_processes=2,
            opponent_inference_processes=2,game_timeout=20,max_turns=50,max_decisions=6000)
        config=evaluation.protocol(dict(evaluation=raw))
        planned=evaluation.schedule(config,HARTFORD_DECKS,'a'*64)
        self.assertEqual({r['index'] for r in planned},set(range(10000)))
        self.assertEqual({r['seed'] for r in planned},set(range(482611030000,482611040000)))
        self.assertEqual(set(Counter((r['learner_deck'],r['opponent_deck'],r['learner_seat'],r['starting_player']) for r in planned).values()),{25})
        self.assertEqual({r['behavior_version'] for r in planned},{200})
        self.assertEqual({r['opponent_version'] for r in planned},{200})
        game=planned[0]
        row=dict(game,trajectories=[],actions=None,status='win' if game['learner_seat']==0 else 'loss',
            winner_seat=game['learner_seat'],draw=False,learner_won=True)
        validate_row(row,game,checkpoint_round=200)
        with self.assertRaises(ValueError):evaluation.protocol(dict(evaluation=dict(raw,games=20000)))
