"""Score a saved curriculum checkpoint against the frozen Control on its weighted paired deals."""
import argparse
import asyncio
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

from curriculum_d_coverage import MANIFEST, atomic, pin, read, seal, sha
from run_curriculum_e_ppo import CONTROL, TRAINING_MANIFEST, direct_score


# These four files are the admitted changes to Control's release in the completed Experiment F.
ENGINE_CHANGES = {
    'examples/evaluate_intermediate_rewards.py': '2051b45a16ccf98d68cd625fada03aaf36a4626cbaa02530ce7d787ef348eec3',
    'examples/train_native_ppo.py': 'eda1606be6c7b8d6fe0ac1fbf0667c79be3b567613b5bd7e61a5be870e8dc6e3',
    'src/patchwork_automaton/replay/experiment_e_training.py': 'e50edd3914e147244ae52aec8f06627d128f3f3d481b2028b1cb35f12dbbca08',
    'src/patchwork_automaton/replay/runtime_227.py': 'dee5a9e3b774cf80b7ee26f92a453e97d711f8ca8b8eeba7096d844460a551a4',
}
# The registered weighted schedule with checkpoint bindings removed.
DEALS_SHA256 = {
    'weighted': '629b9a0ed463c8f845b999c551a6a5447884c655d929573b0b4992653fc1b77c',
}
WEIGHTED_10K_DEALS_SHA256 = '15eca4f064ffcdc1fbcf3bc4686fc805bffc25524f5d100735eda06c6573e7f8'
COHORT_GAMES = 1000
COHORT_BLOCKS = COHORT_GAMES // 4
COHORT_SEED_STRIDE = 1_000_000
# These identify existing two-panel G receipts during a weighted-only resume.
PREVIOUS_DEALS_SHA256 = {**DEALS_SHA256, 'ten-deck': '08a81f1e86300707efc41c57a64b121b1f8da74b7ed7518fd300484dec933a83'}
PREVIOUS_DRIVER_SHA256 = 'd786bde6df0abcc1dfc160f0b75c14fce09f252fd028f8bb9ecbf7bec6e9aa25'
PREVIOUS_SCORER_SHA256 = '8170841b14d502cf98cb77eac5cc6c46606ee6a2313f3bd9a4954be180153a16'
WEIGHTED_1K_DRIVER_SHA256 = 'a38ee3fddc647d002b94ecc1e56a46251b7f6dabfa6ce95b27ee63a1b447d50d'
EXPERIMENT_G_DRIVER_SHA256 = '93d8bef943855746a440c90e470c762b7ecdf4f0206189625cdec380e81404b4'
PRE_METRIC_DRIVER_SHA256 = 'f2fee8f82f5421180144ab8072204061ebf1237bbfeafa8b4692fd863018c898'
# These numbers distinguish two frozen inference replicas; neither checkpoint is updated.
CANDIDATE_VERSION = 1
CONTROL_VERSION = 0


def digest_object(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_model(path, expected):
    if sha(path) != expected or sha(path.with_suffix('.manifest.json')) != MANIFEST:
        raise ValueError(f'Checkpoint or policy manifest differs: {path}')


def default_control_dir():
    raytracer = Path.home() / 'benchmarks/base-models/control'
    if raytracer.is_dir():
        return raytracer
    for parent in Path(__file__).resolve().parents:
        local = parent / 'replays/numpy/base-models/control'
        if local.is_dir():
            return local
    return raytracer


def resolve_control(requested, output, expected=None):
    """Pin the alias once. An existing evaluation keeps the release named in its protocol."""
    directory = requested or default_control_dir()
    previous = output / 'protocol.json'
    if directory.name == 'control' and previous.is_file():
        old = read(previous)
        pinned = old.get('sampler_control_policy_sha256', old['opponent_checkpoint_sha256'])
        if expected is not None and pinned != expected:
            raise ValueError('Requested Control differs from the evaluation already in this directory')
        expected = pinned
        release = old.get('sampler_control_release', old.get('opponent_release'))
        if release is None and pinned == CONTROL:
            release = 'experiment-e-round-0050'
        if not release or Path(release).name != release or release in ('.','..','control'):
            raise ValueError('Existing evaluation lacks a valid frozen Control release')
        directory = directory.parent / release
    directory = directory.resolve(strict=True)
    model = directory / 'policy.keras'
    card_path = directory / 'base-model.json'
    if card_path.is_file():
        card = read(card_path)
        opponent = card['policy_sha256']
        if (card['files'].get('policy.keras') != opponent
                or card['files'].get('policy.manifest.json') != MANIFEST):
            raise ValueError('Control release does not identify its model and encoder manifest')
    else:
        # Some archived deployments of E contain only its frozen model and training manifest.
        card, opponent = {}, CONTROL
    if expected is not None and opponent != expected:
        raise ValueError('Control release differs from the requested checkpoint')
    verify_model(model, opponent)
    evaluation = card.get('evaluation', {})
    if opponent == CONTROL and not evaluation:
        recipe = directory / 'training-manifest.json'
    else:
        if evaluation.get('recipe_sha256') != TRAINING_MANIFEST:
            raise ValueError('Control release does not identify the registered weighted recipe')
        recipe = directory / evaluation['recipe']
    if sha(recipe) != TRAINING_MANIFEST:
        raise ValueError('Weighted evaluation recipe differs from its registered checksum')
    return model, opponent, read(recipe)


def bind_deals(deals, candidate_sha, opponent_sha):
    return [dict(row, partition='evaluation', behavior_version=CANDIDATE_VERSION,
                 opponent_version=CONTROL_VERSION, learner_checkpoint_sha256=candidate_sha,
                 opponent_checkpoint_sha256=opponent_sha) for row in deals]


def weighted_schedule(config, games, paired_deals):
    """Use the frozen family sampler for each independent set of four-leg deal blocks."""
    if games not in (1000, 10000):
        raise ValueError('The registered weighted evaluations have 1000 or 10000 games')
    deals = paired_deals(config, 'weighted')
    if len(deals) != COHORT_GAMES or digest_object(deals) != DEALS_SHA256['weighted']:
        raise ValueError('Weighted decks, deals, seats or starting players differ from the registered first cohort')
    for cohort in range(1, games // COHORT_GAMES):
        seed = config['seed'] + cohort * COHORT_SEED_STRIDE
        rows = paired_deals(dict(config, seed=seed), 'weighted')
        deals.extend(dict(row, index=row['index'] + cohort * COHORT_GAMES,
                          block_id=row['block_id'] + cohort * COHORT_BLOCKS) for row in rows)
    if games == 10000 and digest_object(deals) != WEIGHTED_10K_DEALS_SHA256:
        raise ValueError('Expanded weighted schedule differs from its registered hash')
    return deals


def selfplay_schedule(config, games, seed, paired_deals):
    """Take one seat/start combination per distinct weighted deal."""
    if games < 1:
        raise ValueError('Self-play requires at least one game')
    deals = []
    while len(deals) < games:
        offset = len(deals)
        cohort = paired_deals(dict(config, seed=seed + offset), 'weighted')
        chosen = []
        for row in cohort:
            index = offset + row['block_id']
            if (index < games and row['learner_seat'] == index % 2
                    and row['starting_player'] == f'P{(index // 2) % 2}'):
                chosen.append(dict(row, index=index + 1, block_id=index))
        if not chosen:
            raise ValueError('Missing independently sampled deals')
        deals.extend(sorted(chosen, key=lambda row: row['index']))
    if [r['index'] for r in deals] != list(range(1, games+1)) or len({r['seed'] for r in deals}) != games:
        raise ValueError('Independent self-play requires one unique deal per game')
    return deals


def pin_amendment(path, current, matches_previous):
    """Under the caller's stage lock, preserve the prior receipt before an authorized amendment."""
    if path.is_file():
        old = read(path)
        if old != current and matches_previous(old):
            seal(path.parent / 'before-weighted-only' / path.name, path.read_bytes())
            atomic(path, (json.dumps(current, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())
            return
    pin(path, current)


def pin_evaluation_protocol(path, protocol):
    # Old weighted-only jobs can resume with an identical plan. Keep their original
    # protocol digest for completed receipts and record the newly verified driver.
    if path.is_file():
        old = read(path)
        old_driver = old.get('driver_sha256')
        registered = (old_driver in (EXPERIMENT_G_DRIVER_SHA256, PRE_METRIC_DRIVER_SHA256)
                      or (old_driver == WEIGHTED_1K_DRIVER_SHA256 and protocol['deal_sha256'] == DEALS_SHA256))
        if registered and old_driver != protocol['driver_sha256'] and old == dict(protocol, driver_sha256=old_driver):
            pin(path.parent / 'driver-continuations' / (protocol['driver_sha256'] + '.json'),
                dict(original_protocol_sha256=sha(path), driver_sha256=protocol['driver_sha256']))
            return
    def matches_previous(old):
        schedules = old.get('schedules', {})
        if set(schedules) != {'weighted', 'ten-deck'}:
            return False
        return old == dict(protocol, driver_sha256=PREVIOUS_DRIVER_SHA256, scoring_source_sha256=PREVIOUS_SCORER_SHA256,
                           deal_sha256=PREVIOUS_DEALS_SHA256,
                           schedules={**protocol['schedules'], 'ten-deck': schedules['ten-deck']})
    pin_amendment(path, protocol, matches_previous)


def pin_completion(path, result):
    def matches_previous(old):
        panels = old.get('panels', {})
        if set(panels) != {'weighted', 'ten-deck'}:
            return False
        previous = dict(result, panels={**result['panels'], 'ten-deck': panels['ten-deck']})
        if 'protocol_sha256' in result:
            original = path.parent / 'before-weighted-only/protocol.json'
            if not original.is_file():
                return False
            previous['protocol_sha256'] = sha(original)
        return old == previous
    pin_amendment(path, result, matches_previous)


async def score_panel(directory, plan, pool, candidate, control, workers, temperature, *, blunders=False, selfplay=False):
    from examples.evaluate_arena_imitation import evaluation_row
    from examples.train_native_ppo import admit_game_row, read_collection, record_skip, skip_counts
    from patchwork_automaton.replay.experiment_e_training import paired_summary
    from patchwork_automaton.rl.hartford_evaluation import validate_row

    pin(directory / 'schedule.json', plan)
    expected = {r['index']: r for r in plan}
    opponent_sha, = {r['opponent_checkpoint_sha256'] for r in plan}

    def checked(raw):
        row = evaluation_row(raw)
        schedule_row = expected[row['index']]
        admitted = admit_game_row(row, schedule_row, CANDIDATE_VERSION)
        if admitted['status'] == 'skipped':
            record_skip(directory, admitted)
            return admitted
        if admitted.get('playback_pipeline') != 'direct':
            raise ValueError('Game did not use the registered Direct runtime')
        return validate_row(admitted, schedule_row, checkpoint_round=CANDIDATE_VERSION)

    def completed(raw):
        checked(raw)
        pin(directory / 'results' / f"game-{raw['index']:06d}.json", evaluation_row(raw))

    # A crash between worker handoff and parent-side publication must never reroll a deal.
    results = read_collection(directory, plan, CANDIDATE_VERSION)
    jobs = [dict(index=r['index'], seed=r['seed'], game=r) for r in plan if r['index'] not in results]
    if jobs:
        from patchwork_automaton.neural.inference_processes import weights_digest
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector

        learner = StandardPolicy.load(candidate).model
        opponent = StandardPolicy.load(control).model
        replicas = min(2, workers)
        collector = StandardSelfplayCollector(learner, opponent, workers=workers, inference_processes=replicas,
                                              opponent_inference_processes=replicas)
        try:
            await collector.start(version=CANDIDATE_VERSION, opponent_version=CONTROL_VERSION)
            if (collector.policy_digest != weights_digest(learner.get_weights())
                    or collector.opponent_digest != weights_digest(opponent.get_weights())):
                raise ValueError('Evaluation replicas differ from the saved weights')
            await collector.run_schedule(jobs, game_runner='standard_ppo', output=None, game_timeout=60,
                max_turns=50, max_decisions=6000, greedy=False, temperature=temperature,
                staged_failure_budget=5, combat_declaration_guard=True, payment_reset_limit=3,
                opponent_sha256=opponent_sha, diagnostics=str(directory / 'diagnostics'),
                completed_result_directory=str(directory / 'handoffs'), progress=completed)
        finally:
            await collector.close()
        results = read_collection(directory, plan, CANDIDATE_VERSION)
    if set(results) != set(expected):
        raise ValueError('Missing or unexpected evaluation game receipts')
    games = [checked(results[r['index']]) for r in plan]
    if selfplay:
        from patchwork_automaton.replay.blunder_metrics import summarize_blunders
        measurement = summarize_blunders(games)
        previous = summarize_blunders(dict(game, blunders=(game.get('blunders') or {}).get('v2')) for game in games)
        if previous['coverage'] != measurement['coverage']:
            raise ValueError('Previous and current blunder counts require the same scored games')
        if measurement['native_combat_games'] != measurement['coverage']['scored_games']:
            raise ValueError('Self-play games require native combat evidence')
        return dict(overall=measurement['coverage'], blunders=measurement, blunders_v2=previous, **skip_counts(games))
    # This also verifies a complete four-leg crossing for every originally scheduled deal.
    with_adjudications, _ = paired_summary(games, pool)
    overall = direct_score(games, pool)
    combo = direct_score([r for r in games if r['learner_deck'].startswith('Combo /')], pool)
    result = dict(overall=overall, combo_learner=combo, including_adjudicated=with_adjudications, **skip_counts(games))
    if blunders:
        from patchwork_automaton.replay.blunder_metrics import summarize_blunders
        result['blunders'] = summarize_blunders(games)
    return result


def evaluate(args):
    from blunder_engine import metric_identity, observation_engine

    engine = args.engine_project.resolve(strict=True)
    candidate = args.checkpoint.resolve(strict=True)
    verify_model(candidate, args.checkpoint_sha256)
    control, opponent_sha, manifest = resolve_control(args.control_dir, args.output, args.control_sha256)
    source = {**manifest['source'], **ENGINE_CHANGES}
    saved = args.output / 'protocol.json'
    metric = None
    if saved.is_file():
        metric = read(saved).get('blunder_metric')
        if metric is not None and (args.historical_protocol or metric != metric_identity()):
            raise ValueError('Gameplay blunder definition differs from the saved evaluation')
    elif not args.historical_protocol:
        metric = metric_identity()
    build = observation_engine(engine, source) if metric else nullcontext((engine, source))
    with build as (selected_engine, expected_source):
        return evaluate_engine(args, selected_engine, expected_source, metric, candidate, control, opponent_sha, manifest)


def evaluate_engine(args, engine, expected_source, metric, candidate, control, opponent_sha, manifest):
    config = manifest['config']
    if args.workers < 1:
        raise ValueError('At least one game worker is required')

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(engine / 'src'), str(engine)]
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='-1', KERAS_BACKEND='tensorflow',
                      TF_ENABLE_ONEDNN_OPTS='0', TF_NUM_INTEROP_THREADS='2', TF_NUM_INTRAOP_THREADS='2',
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1',
                      PATCHWORK_ROLLOUT_STORAGE='pickle', PYTHONPATH=os.pathsep.join([str(engine / 'src'), str(engine)]))
    os.environ.pop('AUTOTAP_SCHEDULE_FILE', None)
    from examples import train_native_ppo as trainer
    from patchwork_automaton.replay.experiment_d_training import configure_workers
    from patchwork_automaton.replay.experiment_e_training import paired_deals
    if trainer.PROJECT != engine or trainer.source_pins(outcome_only=True) != expected_source:
        raise ValueError('Evaluation engine differs from the admitted source used for paired play')
    runtime = args.runtime.resolve(strict=True)
    trainer.staged_environment(argparse.Namespace(intermediate_rewards='universal', playback='direct',
        rustmage_root=runtime, rustmage_library=runtime / 'librustmage.so',
        encoder_library=runtime / 'libpatchwork_replay_converter.so'))
    if trainer.runtime_receipt(config) != manifest['runtime']:
        raise ValueError('Direct runtime differs from the Control release')
    configure_workers(config)

    selfplay_seed = getattr(args, 'self_play_seed', None)
    selfplay = selfplay_seed is not None
    if selfplay and metric is None:
        raise ValueError('A self-play measurement requires the active blunder metric')
    sampler_control = control
    sampler_sha = opponent_sha
    if selfplay:
        control = candidate
        opponent_sha = args.checkpoint_sha256
    opponent_name = 'Self-play' if selfplay else 'Control'
    deals = (selfplay_schedule(config, args.games, selfplay_seed, paired_deals) if selfplay
             else weighted_schedule(config, args.games, paired_deals))
    plan = bind_deals(deals, args.checkpoint_sha256, opponent_sha)
    protocol = dict(learner_checkpoint_sha256=args.checkpoint_sha256, opponent_name=opponent_name,
                    opponent_checkpoint_sha256=opponent_sha, policy_manifest_sha256=MANIFEST,
                    control_manifest_sha256=TRAINING_MANIFEST, source_changes=ENGINE_CHANGES,
                    driver_sha256=sha(__file__), scoring_source_sha256=sha(Path(__file__).with_name('run_curriculum_e_ppo.py')),
                    runtime=manifest['runtime'], sampled_temperature=config['policy_temperature'],
                    sampling_seed=config['seed'], family_catalog_sha256=config['family_deck_catalog_sha256'],
                    deal_sha256={'weighted': digest_object(deals)}, schedules={'weighted': digest_object(plan)})
    if not selfplay and opponent_sha != CONTROL:
        protocol['opponent_release'] = control.parent.name
        protocol['opponent_release_manifest_sha256'] = sha(control.parent / 'base-model.json')
    if metric:
        protocol['blunder_metric'] = metric
        protocol['source_changes'] = {k: v for k, v in expected_source.items() if manifest['source'].get(k) != v}
    if selfplay:
        protocol.update(mode='independent-selfplay', sampling_seed=selfplay_seed,
                        weighted_panel_games=args.games, independent_seed_blocks=len(deals),
                        opponent_release=control.parent.name, sampler_control_release=sampler_control.parent.name,
                        sampler_control_policy_sha256=sampler_sha)
    elif args.games == 10000:
        protocol.update(weighted_panel_games=args.games, independent_seed_blocks=args.games // 4,
                        cohort_seeds=[config['seed'] + i * COHORT_SEED_STRIDE for i in range(args.games // COHORT_GAMES)],
                        first_cohort_deals_sha256=DEALS_SHA256['weighted'])
    if args.check_only:
        print(json.dumps(protocol, sort_keys=True), flush=True)
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin_evaluation_protocol(output / 'protocol.json', protocol)
        print(f'Evaluating weighted ({len(plan)} games)', flush=True)
        summary = asyncio.run(score_panel(output / 'weighted', plan, 'weighted', candidate, control,
                                          args.workers, config['policy_temperature'], blunders=metric is not None,
                                          selfplay=selfplay))
        weighted = dict(panel='weighted', learner_checkpoint_sha256=args.checkpoint_sha256,
                        opponent_name=opponent_name, opponent_checkpoint_sha256=opponent_sha, **summary)
        pin(output / 'weighted/summary.json', weighted)
        metrics = {}
        if metric:
            metrics = {f'{role}_blunders_per_game': summary['blunders'][role]['blunders_per_game']
                       for role in ('learner', 'opponent')}
        print(json.dumps(dict(panel='weighted', **summary['overall'], **metrics)), flush=True)
        verify_model(candidate, args.checkpoint_sha256)
        verify_model(control, opponent_sha)
        pin_completion(output / 'completion.json', dict(success=True, protocol_sha256=sha(output / 'protocol.json'),
                                                        panels={'weighted': weighted}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--control-dir', type=Path, help='Defaults to the promoted base-models/control release')
    parser.add_argument('--control-sha256', help='Require this frozen Control identity')
    parser.add_argument('--engine-project', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--games', type=int, default=1000)
    parser.add_argument('--self-play-seed', type=int, help='Sample distinct weighted deals and play --checkpoint in both seats')
    parser.add_argument('--historical-protocol', action='store_true', help='Use the original evaluator for an older frozen launch')
    parser.add_argument('--check-only', action='store_true', help='Verify both checkpoint identities, engine and weighted schedule')
    evaluate(parser.parse_args())
