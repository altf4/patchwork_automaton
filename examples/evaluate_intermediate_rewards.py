"""Score a committed Hartford reward-arm checkpoint against its frozen imitation parent."""
import argparse
import asyncio
from collections import Counter
from pathlib import Path

from examples.evaluate_arena_imitation import evaluation_row
from examples.train_native_ppo import read_collection, runtime_receipt, source_pins, staged_environment
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.replay.native_ppo_experiment import INTERMEDIATE_PROTOCOL, pin_json, read
from patchwork_automaton.rl.hartford_evaluation import outcome_summary, sha256, summarize, validate_row
from patchwork_automaton.rl.hartford_schedule import training_schedule


def reserved_schedule(seed, number, focal_sha, parent_sha):
    """Reuse the 1,000 held-back games from rounds 46–50 at every measurement."""
    rows = [dict(row, partition='evaluation', outcome_only=True, behavior_version=number,
                 opponent_version=0, learner_checkpoint_sha256=focal_sha, opponent_checkpoint_sha256=parent_sha)
            for r in range(46, 51) for row in training_schedule(HARTFORD_DECKS, round_id=r, seed=seed)
            if row['partition'] == 'validation']
    cells = Counter((row['learner_deck'], row['opponent_deck']) for row in rows)
    if (len({row['seed'] for row in rows}) != 1000 or len({row['index'] for row in rows}) != 1000
            or len(cells) != 100 or set(cells.values()) != {10}):
        raise ValueError('Expected ten reserved games for each directed matchup')
    return rows


async def evaluate(args):
    manifest = read(args.run / 'manifest.json')
    config = manifest['config']
    if (config['protocol'] != INTERMEDIATE_PROTOCOL or config['smoke']
            or manifest['source'] != source_pins(outcome_only=True)):
        raise ValueError('Expected a formal intermediate reward run from the same source')
    args.intermediate_rewards = config['intermediate_rewards']
    args.playback = 'direct'
    args.rustmage_library = args.rustmage_root / 'librustmage.so'
    args.encoder_library = args.rustmage_root / 'libpatchwork_replay_converter.so'
    staged_environment(args)
    if runtime_receipt(config) != manifest['runtime']:
        raise ValueError('Evaluation runtime differs from training')
    checkpoint = args.run / 'checkpoints' / f'round-{args.round:04d}' / 'policy.keras'
    parent = args.run / 'control' / 'policy.keras'
    commits = read(args.run / 'report.json')['checkpoints']
    if (commits[str(args.round)]['policy.keras'] != sha256(checkpoint)
            or commits[str(args.round)]['policy.manifest.json'] != sha256(checkpoint.with_suffix('.manifest.json'))
            or config['parent_sha256'] != sha256(parent)
            or config['parent_manifest_sha256'] != sha256(parent.with_suffix('.manifest.json'))):
        raise ValueError('Checkpoint differs from its training receipt')
    plan = reserved_schedule(config['seed'], args.round, commits[str(args.round)]['policy.keras'], config['parent_sha256'])
    output = args.run / 'frozen-opponent' / f'round-{args.round:04d}'
    games = await collect_scores(plan, output, args.round, checkpoint, parent, config['parent_sha256'],
                                 config.get('policy_temperature'), getattr(args, 'workers', 48), 'direct')
    pin_json(output / 'summary.json', dict(arm=config['intermediate_rewards'], round=args.round,
        policy_sha256=commits[str(args.round)]['policy.keras'], opponent_checkpoint_sha256=config['parent_sha256'],
        overall=summarize(games, HARTFORD_DECKS), by_learner_deck={
            deck: outcome_summary(g for g in games if g['learner_deck'] == deck) for deck in HARTFORD_DECKS}))


async def collect_scores(plan, output, number, checkpoint, opponent_path, opponent_sha, temperature, workers, playback,
                         *, opponent_version=0, historical_projection=None):
    """Recover or collect a complete registered schedule against one frozen opponent."""
    expected = {row['index']: row for row in plan}
    pin_json(output / 'schedule.json', plan)

    def checked(game):
        index = game['index']
        row = validate_row(evaluation_row(game), expected[index], checkpoint_round=number)
        if row.get('playback_pipeline') != playback:
            raise ValueError('Evaluation playback differs from the registered protocol')
        return row

    def completed(game):
        row = checked(game)
        pin_json(output / 'results' / f"game-{row['index']:06d}.json", row)

    # Recover a completed worker handoff even if the parent process stopped
    # before writing its result. Use the same checksummed receipts as training.
    results = read_collection(output, plan, number)
    jobs = [dict(index=r['index'], seed=r['seed'], game=r) for r in plan if r['index'] not in results]
    if jobs:
        if temperature is None:
            raise ValueError('Evaluation requires the registered policy sampling temperature')
        from patchwork_automaton.neural.inference_processes import weights_digest
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
        learner = StandardPolicy.load(checkpoint).model
        opponent = StandardPolicy.load(opponent_path).model
        if historical_projection is not None:
            opponent.historical_runtime_projection = historical_projection
        collector = StandardSelfplayCollector(learner, opponent, workers=workers,
                                               inference_processes=min(2, workers),
                                               opponent_inference_processes=min(2, workers))
        try:
            await collector.start(version=number, opponent_version=opponent_version)
            if (collector.policy_digest != weights_digest(learner.get_weights())
                    or collector.opponent_digest != weights_digest(opponent.get_weights())):
                raise ValueError('Evaluation inference replicas differ from the saved checkpoints')
            await collector.run_schedule(jobs, game_runner='standard_ppo', output=None, game_timeout=60,
                max_turns=50, max_decisions=6000, greedy=False, temperature=temperature,
                staged_failure_budget=5, combat_declaration_guard=True, payment_reset_limit=3,
                opponent_sha256=opponent_sha, diagnostics=str(output/'diagnostics'),
                completed_result_directory=str(output/'handoffs'), progress=completed)
        finally:
            await collector.close()
        results = read_collection(output, plan, number)
    if set(results) != set(expected):
        raise RuntimeError('Incomplete frozen-opponent evaluation')
    games = [checked(results[row['index']]) for row in plan]
    return games


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--rustmage-root', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--round', type=int, required=True, choices=range(1, 51), metavar='1..50')
    asyncio.run(evaluate(parser.parse_args()))
