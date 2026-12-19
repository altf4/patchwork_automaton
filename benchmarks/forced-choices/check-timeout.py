"""Reproduce the encountered long-running game with forced advancement disabled."""
import asyncio
import json
import os
from pathlib import Path
import socket
import benchmark as bench


async def main():
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    root = Path('/home/altf4/benchmarks/rustmage-forced-choices-20261109')
    previous = root / 'results/single-cpu-v2'
    output = root / 'results/timeout-control'
    output.mkdir(exist_ok=False)
    checkpoint = Path('/home/altf4/benchmarks/hartford-identity-ppo-20261102/run-v1/checkpoints/round-0100/policy.keras')
    game = next(g for g in json.loads((previous / 'schedule-1.json').read_text()) if g['index'] == 777)
    configure_runtime('cpu', hide_gpu=True)
    with device_scope('cpu'):
        model = StandardPolicy.load(checkpoint).model
    collector = StandardSelfplayCollector(model, model, workers=1)
    collector.pool._initializer = bench.initialize
    try:
        await collector.start(version=100, opponent_version=100)
        rows = await collector.run_schedule([dict(seed=game['seed'], index=777, game=game)],
            game_runner='standard_ppo', output=output / 'trajectories', diagnostics=output / 'diagnostics',
            game_timeout=120, max_turns=50, max_decisions=6000, opponent_version=100,
            opponent_sha256=bench.sha(checkpoint), greedy=False, skip_forced_choices=False)
        bench.save(output / 'games.json', rows)
        from patchwork_automaton.neural.rollout_records import read_trajectory
        treated = json.loads((previous / 'failed-game.json').read_text())
        before = list(read_trajectory(rows[0]['trajectories'][0]['path']))
        after = list(read_trajectory(treated['trajectories'][0]['path']))
        matching = sum(a.action == b.action and bench.feature_digest(a.arrays) == bench.feature_digest(b.arrays)
                       for a, b in zip(before, after))
        bench.save(output / 'comparison.json', dict(control_status=rows[0]['status'],
            control_reason=rows[0].get('reason'), control_samples=len(before), treatment_samples=len(after),
            identical_policy_input_action_prefix=matching, seed=game['seed']))
    finally:
        await collector.close()


if __name__ == '__main__':
    if socket.gethostname().split('.')[0] != 'raytracer':
        raise SystemExit('Run only on raytracer')
    os.sched_setaffinity(0, {2})
    asyncio.run(main())
