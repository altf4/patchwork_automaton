"""Register, train and evaluate the matched Hartford decklist visibility study."""
import argparse
import asyncio
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from examples import train_native_ppo as ppo
from patchwork_automaton.replay import decklist_experiment as study
from patchwork_automaton.replay.native_ppo_experiment import digest_object, pin_json, read, verify_historical
from patchwork_automaton.rl.hartford_evaluation import sha256


def set_runtime(paths):
    ppo.staged_environment(SimpleNamespace(outcome_only=True, playback='python',
        **{k: Path(v) for k,v in paths.items()}))


def runtime():
    from examples.evaluate_arena_imitation import runtime_pins
    from patchwork_automaton.replay.native_playback import library_path
    return dict(runtime_pins(), playback_pipeline='python', encoder_library_sha256=sha256(library_path()))


def source_revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ppo.PROJECT, text=True).strip()


def verify_study(plan):
    spec = study.register_plan(plan['seeds'], plan['evaluation_seed'], plan['deals_per_matchup_and_seat'],
                               plan['rounds'], plan['candidates'])
    set_runtime(plan['runtime_paths'])
    if (any(plan[k] != v for k,v in spec.items())
            or plan['source_revision'] != source_revision()
            or plan['source_digest'] != digest_object(ppo.source_pins(outcome_only=True))
            or plan['runtime'] != runtime()
            or plan['parent_sha256'] != sha256(plan['parent'])
            or plan['parent_manifest_sha256'] != sha256(Path(plan['parent']).with_suffix('.manifest.json'))):
        raise ValueError('Study inputs differ from the registered protocol')
    verify_historical(plan['historical_opponents'])


def initialize(args):
    from patchwork_automaton.backends.rustmage import RustMageMatch
    from patchwork_automaton.baselines.standard_decks import standard_deck
    from patchwork_automaton.replay.hartford_native_features import NativeEncoder, VERSION
    pools = study.registrations()
    plan = study.register_plan(args.seeds, args.evaluation_seed, args.deals, args.rounds, args.candidates)
    paths = dict(rustmage_root=str(args.rustmage_root.resolve()),
                 rustmage_library=str(args.rustmage_library.resolve()),
                 encoder_library=str(args.encoder_library.resolve()))
    parent = args.parent.resolve()
    manifest = read(parent.with_suffix('.manifest.json'))
    if (manifest.get('representation') != VERSION or
            manifest != json.loads(json.dumps(NativeEncoder(manifest['cards']).manifest()))):
        raise ValueError('Expected a Hartford v6 checkpoint with its original catalogue and manifest')
    set_runtime(paths)
    # Preflight the actual binary and both private observation handles. Builds
    # predating the optional visibility extension share the numerical schema.
    deck = standard_deck(next(iter(pools['training'])), catalog='hartford')
    with RustMageMatch(deck, deck, seed=0, decklist_visibility=('B', 'C')) as match:
        for seat, mode in enumerate(('B', 'C')):
            view = match._raw(f'P{seat}')['decklist_visibility']
            if view['version'] != 1 or view['mode'] != mode or view['own']['status'] != 'complete':
                raise ValueError('Runtime failed the private decklist observation preflight')
    plan.update(runtime_paths=paths, runtime=runtime(), parent=str(parent), parent_sha256=sha256(parent),
        parent_manifest_sha256=sha256(parent.with_suffix('.manifest.json')),
        historical_opponents=verify_historical(read(args.historical)), source_revision=source_revision(),
        source_digest=digest_object(ppo.source_pins(outcome_only=True)),
        encoder_fingerprints={m: NativeEncoder(manifest['cards'], visibility_mode=m).manifest()['fingerprint']
                              for m in study.ARMS}, update_budget=dict(epochs=2, train_batch=512, rounds=args.rounds,
                              critic_warmup_round=1, learning_rate=.0001, value_learning_rate=.0003))
    pin_json(args.study / 'study.json', plan)


def run_dir(root, mode, seed):
    return root / f'seed-{seed}' / mode


def train(args, plan):
    if args.seed not in plan['seeds']:
        raise ValueError('Unregistered training seed')
    output = run_dir(args.study, args.arm, args.seed)
    train_args = ppo.parser().parse_args([
        '--parent', plan['parent'], '--parent-sha256', plan['parent_sha256'], '--protocol', 'staged-selfplay',
        '--outcome-only', '--output', str(output), '--seed', str(args.seed), '--playback', 'python',
        '--rounds', str(plan['rounds']), '--warmup-games', '0', '--weight-seed', str(args.seed % 2**32),
        '--workers', str(args.workers), '--device', args.device, '--reserve-gib', str(args.reserve_gib),
        '--input-mib', str(args.input_mib), *(['--resume'] if args.resume else [])])
    train_args.decklist_plan, train_args.visibility_mode = plan, args.arm
    os.environ.setdefault('PATCHWORK_ROLLOUT_STORAGE', 'pickle')
    asyncio.run(ppo.run(train_args))


async def score(directory, plan, phase, mode, seed, number, workers):
    from examples.evaluate_intermediate_rewards import collect_scores
    config = read(directory / 'manifest.json')['config']
    if (config['protocol'] != study.PROTOCOL or config['study_sha256'] != digest_object(plan)
            or config['feature_fingerprint'] != plan['encoder_fingerprints'][mode]
            or (config['visibility_mode'], config['seed']) != (mode, seed)
            or read(directory / 'completion.json')['completed_rounds'] != plan['rounds']):
        raise ValueError('Expected a completed arm from this registered study')
    checkpoint = directory / 'checkpoints' / f'round-{number:04d}' / 'policy.keras'
    saved = read(directory / 'report.json')['checkpoints'][str(number)]
    if (sha256(checkpoint) != saved['policy.keras'] or
            sha256(checkpoint.with_suffix('.manifest.json')) != saved['policy.manifest.json']):
        raise ValueError('Selected checkpoint differs from its training receipt')
    # Raw game receipts remain on disk. Keep the paired analysis columns across
    # checkpoints and seeds, including the opponent that produced each result.
    columns = ('learner_deck', 'opponent_deck', 'learner_seat', 'seed', 'starting_player',
               'opponent_version', 'learner_won', 'adjudicated', 'reason')
    scores = []
    for version in plan['frozen_opponent_versions']:
        if version == 0:
            opponent = Path(plan['parent'])
            opponent_sha = plan['parent_sha256']
            projection = None
        else:
            entry = plan['historical_opponents'][str(version)]
            opponent = Path(entry['path']) / 'policy.keras'
            opponent_sha = entry['hashes']['policy.keras']
            projection = config['historical_runtime_projection']
        if sha256(opponent) != opponent_sha:
            raise ValueError('Frozen panel checkpoint differs from its registered hash')
        rows = study.eval_rows(plan, phase, mode, number, saved['policy.keras'], opponent_sha,
                               opponent_version=version)
        output = directory / phase / f'round-{number:04d}' / study.OPPONENT_NAMES[version]
        results = await collect_scores(rows, output, number, checkpoint, opponent, opponent_sha,
            config['policy_temperature'], workers, 'python', opponent_version=version,
            historical_projection=projection)
        scores.extend({key: row[key] for key in columns if key in row} for row in results)
    return scores


async def evaluate(args, plan):
    selections = {}
    points = list(product(plan['seeds'], study.ARMS))
    for seed, mode in points:
        directory = run_dir(args.study, mode, seed)
        candidates = {n: await score(directory, plan, 'validation', mode, seed, n, args.workers)
                      for n in plan['candidates']}
        chosen = study.select_checkpoint(candidates)
        number = chosen['round']
        chosen['checkpoint_sha256'] = sha256(directory / 'checkpoints' / f'round-{number:04d}' / 'policy.keras')
        selections[f'{seed}/{mode}'] = chosen
    # Freeze all choices together before collecting a single test result.
    pin_json(args.study / 'selections.json', dict(study_sha256=digest_object(plan), selections=selections))
    outcomes = {}
    for seed, mode in points:
        directory = run_dir(args.study, mode, seed)
        number = selections[f'{seed}/{mode}']['round']
        outcomes[seed,mode] = await score(directory, plan, 'test', mode, seed, number, args.workers)
    opponent_hashes = {study.OPPONENT_NAMES[0]: plan['parent_sha256']}
    for version, entry in plan['historical_opponents'].items():
        opponent_hashes[study.OPPONENT_NAMES[int(version)]] = entry['hashes']['policy.keras']
    pin_json(args.study / 'report.json', dict(study_sha256=digest_object(plan),
             selections=selections, frozen_opponent_hashes=opponent_hashes, **study.paired_report(plan, outcomes)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('register', help='Pin inputs, budgets, checkpoint candidates and whole-deck splits')
    init.add_argument('--parent', type=Path, required=True)
    init.add_argument('--historical', type=Path, required=True, help='Pinned identity 25/50/75 manifest')
    for name in ('rustmage-root', 'rustmage-library', 'encoder-library'):
        init.add_argument('--'+name, type=Path, required=True)
    init.add_argument('--seeds', nargs='+', type=int, default=[310000, 410000, 510000])
    init.add_argument('--evaluation-seed', type=int, default=710000)
    init.add_argument('--deals', type=int, default=8, help='Deals per directed matchup and physical learner seat')
    init.add_argument('--rounds', type=int, default=50)
    init.add_argument('--candidates', type=int, nargs='+', default=[10,25,50])
    single = commands.add_parser('train', help='Train one registered arm and seed')
    single.add_argument('--arm', choices=study.ARMS, required=True)
    single.add_argument('--seed', type=int, required=True)
    scoring = commands.add_parser('evaluate', help='Select every checkpoint on validation and report the matched test')
    for command in (init, single, scoring):
        command.add_argument('--study', required=True, type=Path)
    for command in (single, scoring):
        command.add_argument('--workers', type=int, default=8)
    single.add_argument('--device', choices=['cpu','gpu'], default='cpu')
    single.add_argument('--reserve-gib', type=int, default=2)
    single.add_argument('--input-mib', type=int, default=512)
    single.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.command == 'register':
        initialize(args)
        return
    plan = read(args.study / 'study.json')
    verify_study(plan)
    if args.command == 'train':
        train(args, plan)
    else:
        asyncio.run(evaluate(args, plan))


if __name__ == '__main__':
    main()
