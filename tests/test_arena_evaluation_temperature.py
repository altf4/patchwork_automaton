"""Evaluation records and forwards action selection, and rejects incompatible resume."""
import asyncio
import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from examples import evaluate_arena_imitation as evaluation


def test_comparison_schedule_balances_all_decks_seats_and_starts():
    schedule = evaluation.evaluation_schedule(832611150000, 1)
    cells = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player'])
                    for r in schedule)
    assert len(schedule) == len(cells) == 400
    assert set(cells.values()) == {1}
    assert not ({r['seed'] for r in schedule} &
                {r['seed'] for r in evaluation.evaluation_schedule(832611130000, 5)})


@pytest.mark.parametrize('temperature,greedy', [(1.0, False), (0.5, False), (1.0, True)])
def test_selection_reaches_collector_and_pins_resume(tmp_path, temperature, greedy):
    policy = tmp_path / 'policy.keras'
    policy.write_bytes(b'frozen-policy')
    policy.with_suffix('.manifest.json').write_text('{}')
    args = SimpleNamespace(policy=policy, output=tmp_path/'evaluation', seed=832611150000,
        repeats=1, smoke=False, workers=2, game_timeout=60, temperature=temperature, greedy=greedy)
    planned = evaluation.evaluation_schedule(args.seed, 1)[:1]
    calls = []

    class Collector:
        def __init__(self, *a, **kw):
            pass

        async def start(self, **kw):
            pass

        async def run_schedule(self, jobs, *, progress, **options):
            calls.append(options)
            for job in jobs:
                game = job['game']
                progress(dict(game, status='win', draw=False, adjudicated=False,
                    winner_seat=game['learner_seat'], winner_deck=game['learner_deck'],
                    learner_won=True, trajectories=[], behavior_version=0))

        async def close(self):
            pass

    model = SimpleNamespace(get_weights=lambda: [])
    with patch('patchwork_automaton.neural.standard_policy.StandardPolicy.load',
               return_value=SimpleNamespace(model=model)), \
         patch('patchwork_automaton.rl.rustmage_processes.ProcessGameCollector', Collector), \
         patch.object(evaluation, 'runtime_pins', return_value={'revision': 'test'}), \
         patch.object(evaluation, 'evaluation_schedule', return_value=planned):
        asyncio.run(evaluation.evaluate(args))
        assert calls[0]['temperature'] == temperature
        assert calls[0]['greedy'] == greedy
        assert calls[0]['max_turns'] == 50 and calls[0]['max_decisions'] == 6000
        protocol = json.loads((args.output/'protocol.json').read_text())
        assert protocol['temperature'] == temperature
        assert protocol['mode'] == ('greedy' if greedy else 'sampled')
        asyncio.run(evaluation.evaluate(args))
        assert len(calls) == 1  # Completed games are not replayed.
        args.temperature = 0.25
        with pytest.raises(ValueError, match='Existing artifact differs'):
            asyncio.run(evaluation.evaluate(args))
        assert len(calls) == 1
