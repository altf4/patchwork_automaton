"""Score a saved curriculum checkpoint directly against the frozen Control on both paired panels."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

from curriculum_d_coverage import MANIFEST, pin, read, sha
from run_curriculum_e_ppo import CONTROL, TRAINING_MANIFEST, direct_score


# These four files are the admitted changes to Control's release in the completed Experiment F.
ENGINE_CHANGES = {
    'examples/evaluate_intermediate_rewards.py': '2051b45a16ccf98d68cd625fada03aaf36a4626cbaa02530ce7d787ef348eec3',
    'examples/train_native_ppo.py': 'eda1606be6c7b8d6fe0ac1fbf0667c79be3b567613b5bd7e61a5be870e8dc6e3',
    'src/patchwork_automaton/replay/experiment_e_training.py': 'e50edd3914e147244ae52aec8f06627d128f3f3d481b2028b1cb35f12dbbca08',
    'src/patchwork_automaton/replay/runtime_227.py': 'dee5a9e3b774cf80b7ee26f92a453e97d711f8ca8b8eeba7096d844460a551a4',
}
PANELS = {'weighted': 'weighted', 'ten-deck': 'hartford'}
# Hashes of the final Control-panel schedules with checkpoint bindings removed.
DEALS_SHA256 = {
    'weighted': '629b9a0ed463c8f845b999c551a6a5447884c655d929573b0b4992653fc1b77c',
    'ten-deck': '08a81f1e86300707efc41c57a64b121b1f8da74b7ed7518fd300484dec933a83',
}
# These numbers distinguish two frozen inference replicas; neither checkpoint is updated.
CANDIDATE_VERSION = 1
CONTROL_VERSION = 0


def digest_object(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_model(path, expected):
    if sha(path) != expected or sha(path.with_suffix('.manifest.json')) != MANIFEST:
        raise ValueError(f'Checkpoint or policy manifest differs: {path}')


def bind_deals(deals, candidate_sha):
    return [dict(row, partition='evaluation', behavior_version=CANDIDATE_VERSION,
                 opponent_version=CONTROL_VERSION, learner_checkpoint_sha256=candidate_sha,
                 opponent_checkpoint_sha256=CONTROL) for row in deals]


async def score_panel(directory, plan, pool, candidate, control, workers, temperature):
    from examples.evaluate_arena_imitation import evaluation_row
    from examples.train_native_ppo import admit_game_row, read_collection, record_skip, skip_counts
    from patchwork_automaton.replay.experiment_e_training import paired_summary
    from patchwork_automaton.rl.hartford_evaluation import validate_row

    pin(directory / 'schedule.json', plan)
    expected = {r['index']: r for r in plan}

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
                opponent_sha256=CONTROL, diagnostics=str(directory / 'diagnostics'),
                completed_result_directory=str(directory / 'handoffs'), progress=completed)
        finally:
            await collector.close()
        results = read_collection(directory, plan, CANDIDATE_VERSION)
    if set(results) != set(expected):
        raise ValueError('Missing or unexpected evaluation game receipts')
    games = [checked(results[r['index']]) for r in plan]
    # This also verifies a complete four-leg crossing for every originally scheduled deal.
    with_adjudications, _ = paired_summary(games, pool)
    overall = direct_score(games, pool)
    combo = direct_score([r for r in games if r['learner_deck'].startswith('Combo /')], pool)
    return dict(overall=overall, combo_learner=combo, including_adjudicated=with_adjudications,
                **skip_counts(games))


def evaluate(args):
    engine = args.engine_project.resolve(strict=True)
    control_dir = args.control_dir.resolve(strict=True)
    candidate = args.checkpoint.resolve(strict=True)
    control = control_dir / 'policy.keras'
    verify_model(candidate, args.checkpoint_sha256)
    verify_model(control, CONTROL)
    if sha(control_dir / 'training-manifest.json') != TRAINING_MANIFEST:
        raise ValueError('Control training manifest differs')
    manifest = read(control_dir / 'training-manifest.json')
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
    if trainer.PROJECT != engine or trainer.source_pins(outcome_only=True) != {**manifest['source'], **ENGINE_CHANGES}:
        raise ValueError('Evaluation engine differs from the admitted source used for the paired panels')
    runtime = args.runtime.resolve(strict=True)
    trainer.staged_environment(argparse.Namespace(intermediate_rewards='universal', playback='direct',
        rustmage_root=runtime, rustmage_library=runtime / 'librustmage.so',
        encoder_library=runtime / 'libpatchwork_replay_converter.so'))
    if trainer.runtime_receipt(config) != manifest['runtime']:
        raise ValueError('Direct runtime differs from the Control release')
    configure_workers(config)

    plans = {}
    for name, pool in PANELS.items():
        deals = paired_deals(config, pool)
        if digest_object(deals) != DEALS_SHA256[name]:
            raise ValueError(f'{name} decks, deals, seats or starting players differ from the registered panel')
        plans[name] = bind_deals(deals, args.checkpoint_sha256)
    protocol = dict(learner_checkpoint_sha256=args.checkpoint_sha256, opponent_name='Control',
                    opponent_checkpoint_sha256=CONTROL, policy_manifest_sha256=MANIFEST,
                    control_manifest_sha256=TRAINING_MANIFEST, source_changes=ENGINE_CHANGES,
                    driver_sha256=sha(__file__), scoring_source_sha256=sha(Path(__file__).with_name('run_curriculum_e_ppo.py')),
                    runtime=manifest['runtime'], sampled_temperature=config['policy_temperature'],
                    sampling_seed=config['seed'], family_catalog_sha256=config['family_deck_catalog_sha256'],
                    deal_sha256=DEALS_SHA256, schedules={name: digest_object(rows) for name, rows in plans.items()})
    if args.check_only:
        print(json.dumps(protocol, sort_keys=True), flush=True)
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin(output / 'protocol.json', protocol)
        panels = {}
        for name, pool in PANELS.items():
            print(f'Evaluating {name} ({len(plans[name])} games)', flush=True)
            summary = asyncio.run(score_panel(output / name, plans[name], pool, candidate, control,
                                              args.workers, config['policy_temperature']))
            panels[name] = dict(panel=name, learner_checkpoint_sha256=args.checkpoint_sha256,
                                opponent_name='Control', opponent_checkpoint_sha256=CONTROL, **summary)
            pin(output / name / 'summary.json', panels[name])
            print(json.dumps(dict(panel=name, **summary['overall'])), flush=True)
        verify_model(candidate, args.checkpoint_sha256)
        verify_model(control, CONTROL)
        pin(output / 'completion.json', dict(success=True, protocol_sha256=sha(output / 'protocol.json'),
                                             panels=panels))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--control-dir', required=True, type=Path)
    parser.add_argument('--engine-project', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--check-only', action='store_true', help='Verify both checkpoint identities, engine and schedules')
    evaluate(parser.parse_args())
