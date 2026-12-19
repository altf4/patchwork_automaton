"""Read-only semantic audit of the bounded Hartford imitation verification."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, context):
    if isinstance(value, dict):
        for key, item in value.items():
            finite(item, context + '/' + str(key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite(item, context)
    elif isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite result: ' + context)


def audit_resolved_failures(base, selected, launch):
    """Only the exact preserved pre-recovery failures are resolved."""
    resolved = launch.get('resolved_failures', {})
    require(isinstance(resolved, dict) and resolved, 'Recovery lacks pinned original failures')
    for name, digest in resolved.items():
        path = Path(name)
        require(path.is_absolute() and path.is_file() and sha(path) == digest,
                'Preserved resolved failure changed: ' + name)
    found = set(base.glob('*failure.json'))
    roots = {base / 'acceptance-v1', base / 'results-v1', selected}
    if launch.get('recovery', {}).get('control'):
        roots.add(Path(launch['recovery']['control']))
    if launch.get('recovery', {}).get('original_output'):
        roots.add(Path(launch['recovery']['original_output']))
    for previous in launch.get('previous_recoveries', []):
        roots.add(Path(previous['control']))
        roots.add(Path(previous['original_output']))
        roots.add(Path(previous['selected_output']))
    for root in roots:
        found.update(root.rglob('*failure.json'))
    for path in found:
        name = str(path.resolve())
        require(name in resolved and sha(path) == resolved[name],
                'New or changed unresolved failure: ' + name)
    require(set(resolved).issubset({str(path.resolve()) for path in found}),
            'Resolved failure inventory does not match preserved run evidence')
    return len(resolved)


def audit_streaming_inputs(base, selected, launch):
    """Require bounded zero-update admission and exact retained-input parity."""
    control = Path(launch.get('streaming_input_control', launch['recovery']['control']))
    proof_path = control / 'packing-validation.json'
    proof = read(proof_path)
    require(proof['status'] == 'passed' and proof['games'] == 20,
            'Retained acceptance packing proof is missing or incomplete')
    require(proof['new_games'] == proof['training_updates'] == proof['model_constructions'] == 0,
            'Packing parity must not run games or models')
    require(proof['heldout_labels_and_game_order_exact'] is True and proof['address_space_limit_restored'] is True,
            'Packing parity changed labels/order or process limits')
    require(proof['address_space_limit_before'] == proof['address_space_limit_after'],
            'Packing validation changed original process limits')
    for key in ('legacy_virtual_limit_bytes', 'streaming_virtual_limit_bytes'):
        require(0 < proof[key] <= 8*1024**3, 'Packing validation exceeded its host admission')
    require(proof['maximum_encoded_bytes'] == 1024**3, 'Packing validation changed encoded input limit')
    for partition in ('training', 'validation'):
        require(proof['comparisons'][partition]['all_values_bitwise_equal'] is True
                and proof['comparisons'][partition]['arrays'] > 0,
                'Old/new packed inputs differ')
    for pins in (proof['input_hashes'], proof['source_hashes']):
        for path, digest in pins.items():
            require(sha(path) == digest, 'Packing proof input or operation changed: ' + path)
    admission_path = selected / 'input-admission.json'
    admission, started = read(admission_path), read(selected / 'training-started.json')
    require(admission['zero_training_updates'] is True, 'Admission performed an update')
    require(admission['maximum_encoded_bytes'] == 1024**3 and 0 < admission['packed_bytes'] <= 1024**3,
            'Full-data admission changed encoded input limit')
    require(0 < admission['host_preparation_virtual_limit_bytes'] <= 8*1024**3,
            'Full-data preparation exceeded its host admission')
    require(admission['address_space_limit_restored'] is True
            and admission['address_space_limit_before'] == admission['address_space_limit_after'],
            'Full-data preparation did not restore original process limits')
    require(admission['dataset_sha256'] == sha(selected / 'dataset.json'), 'Admission used a different dataset')
    for key in ('train_choices', 'holdout_choices', 'packed_bytes', 'dataset_sha256',
                'packed_array_hashes', 'host_preparation_virtual_limit_bytes'):
        require(admission[key] == started[key], 'Fitting inputs differ from bounded admission: ' + key)
    require((admission['train_choices'], admission['holdout_choices']) == (530375, 130925),
            'The completed demonstration dataset changed')
    require(set(admission['packed_array_hashes']) == {'training', 'validation'}, 'Incomplete packed input hash inventory')
    require(all(len(digest) == 64 for hashes in admission['packed_array_hashes'].values() for digest in hashes.values()),
            'Invalid packed array digest')
    return dict(packing_validation_sha256=sha(proof_path), input_admission_sha256=sha(admission_path),
                packed_bytes=admission['packed_bytes'], host_preparation_virtual_limit_bytes=admission['host_preparation_virtual_limit_bytes'],
                original_order_and_labels_exact=True, fitting_inputs_match_admission=True,
                zero_games_or_updates_during_validation=True)


def expected_schedule(decks, seed, *, smoke=False, evaluation=False):
    """Independent explicit schedule construction, without driver.schedule."""
    pairs = list(zip(decks, decks[1:] + decks[:1])) if smoke else [(a, b) for a in decks for b in decks]
    result = []
    for learner, opponent in pairs:
        strata = [(0, 0), (1, 1)] if smoke and not evaluation else [(0, 0), (0, 1), (1, 0), (1, 1)]
        for seat, start in strata:
            for repetition in range(1 if smoke or evaluation else 5):
                physical = [opponent, opponent]
                physical[seat] = learner
                split = 'validation' if (decks.index(learner) % 5 == 4 if smoke else repetition == 4) else 'training'
                result.append(dict(index=len(result), seed=seed + len(result), decks=physical,
                    deck_catalog='hartford', learner_deck=learner, opponent_deck=opponent,
                    learner_seat=seat, starting_player='P' + str(start),
                    partition='evaluation' if evaluation else split, opponent_kind='scripted'))
    return result


def summary(rows):
    wins = sum(row['learner_won'] for row in rows)
    draws = sum(row['draw'] for row in rows)
    n = len(rows)
    score = (wins + draws / 2) / n
    radius = math.sqrt(math.log(40) / (2 * n))
    return dict(games=n, wins=wins, losses=n - wins - draws, draws=draws,
                score=score, score_ci95=[max(0., score - radius), min(1., score + radius)],
                adjudications=dict(Counter(row['reason'] for row in rows if row.get('adjudicated'))))


def metric_audit(metric, *, held_games, deck_counts, kind_counts):
    finite(metric, 'metrics')
    total = sum(held_games.values())
    require(metric['overall']['samples'] == total, 'Holdout sample total differs')
    require(set(metric['games']) == set(map(str, held_games)), 'Holdout game identities differ')
    for game, count in held_games.items():
        require(metric['games'][str(game)]['samples'] == count, 'Holdout game denominator differs')
    for key in ('cross_entropy', 'accuracy'):
        value = sum(metric['games'][str(g)][key] * n for g, n in held_games.items()) / total
        # The driver reports NumPy float32 reductions, whereas these weighted
        # per-game reductions use Python doubles. Allow only that rounding scale.
        require(math.isclose(value, metric['overall'][key], rel_tol=2e-6, abs_tol=2e-7), 'Holdout aggregate differs')
    require({k: v['samples'] for k, v in metric['decks'].items()} == dict(deck_counts), 'Holdout deck denominators differ')
    require({k: v['samples'] for k, v in metric['action_kinds'].items()} == dict(kind_counts), 'Holdout action denominators differ')
    nonpass = total - kind_counts.get('Pass', 0)
    require(metric['non_pass']['samples'] == nonpass, 'Non-pass denominator differs')
    for key in ('cross_entropy', 'accuracy'):
        value = sum(metric['action_kinds'][k][key] * n for k, n in kind_counts.items() if k != 'Pass') / nonpass
        require(math.isclose(value, metric['non_pass'][key], rel_tol=2e-6, abs_tol=2e-7), 'Non-pass aggregate differs')
    for part in [metric['overall'], metric['non_pass'], *metric['games'].values(), *metric['decks'].values(), *metric['action_kinds'].values()]:
        require(0 <= part['accuracy'] <= 1 and part['cross_entropy'] >= 0, 'Invalid accuracy or cross entropy')


def audit_dataset(root, decks, seed, smoke):
    from examples.verify_hartford_imitation import read_frames
    from patchwork_automaton.neural.compact_identity import PackedBuilder
    from patchwork_automaton.neural.standard_features import StandardEncoder
    expected = expected_schedule(decks, seed, smoke=smoke)
    require(read(root / 'teacher-schedule.json') == expected, 'Demonstration schedule changed')
    dataset = read(root / 'dataset.json')
    rows = dataset['games']
    require(len(rows) == len(expected), 'Demonstration total differs')
    files = sorted((root / 'teacher-games').glob('game-*/outcome.json'))
    require(len(files) == len(rows), 'Missing or extra teacher outcomes')
    counts, held_games, deck_counts, kind_counts = Counter(), Counter(), Counter(), Counter()
    for row, planned in zip(rows, expected):
        require(all(row.get(k) == v for k, v in planned.items()), 'Demonstration row identity differs')
        require(read(root / 'teacher-games' / f"game-{row['index']:06d}" / 'outcome.json') == row, 'Dataset disagrees with original outcome')
        require(row['status'] in ('win', 'loss', 'draw'), 'Failed teacher attempt')
        require(row['draw'] is (row['winner_seat'] is None), 'Teacher draw/winner mismatch')
        require(row['status'] == ('draw' if row['draw'] else 'win' if row['winner_seat'] == 0 else 'loss'), 'Teacher status mismatch')
        path = Path(row['records_path'])
        require(path.resolve().parent == (root / 'teacher-games' / f"game-{row['index']:06d}").resolve(), 'Teacher path escapes its game')
        require(sha(path) == row['records_sha256'], 'Teacher decision file changed')
        records, valid, truncated = read_frames(path)
        require((len(records), valid, truncated) == (row['samples'], row['valid_prefix_bytes'], row['truncated_tail_bytes']), 'Teacher frame counts differ')
        require(records and (not truncated or row.get('reason') == 'wall_clock_timeout'), 'Unexpected empty/truncated teacher record')
        if row.get('adjudicated'):
            require(row.get('reason') in ('wall_clock_timeout', 'turn_limit', 'decision_limit'), 'Unknown teacher adjudication')
            require(Path(row['diagnostics']).is_dir(), 'Missing teacher diagnostics')
        builder = PackedBuilder(max_bytes=1024**3)
        for item in records:
            record = item['record']
            require(record.deck == decks.index(row['decks'][item['player']]), 'Teacher record deck differs from acting seat')
            require(record.kind == StandardEncoder.actions.index(item['action_kind']), 'Teacher action kind metadata differs')
            for name, value in vars(record).items():
                for array in value if isinstance(value, tuple) else (value,):
                    if isinstance(array, np.ndarray):
                        require(np.isfinite(array).all(), 'Nonfinite teacher feature')
            builder.append(record)
            if row['partition'] == 'validation':
                held_games[row['index']] += 1
                deck_counts[decks[record.deck]] += 1
                kind_counts[item['action_kind']] += 1
        builder.finish()
        require(row['compact_bytes'] == sum(x['record'].nbytes for x in records), 'Teacher byte accounting differs')
        require(row['samples_by_seat'] == dict(Counter(str(x['player']) for x in records)), 'Teacher seat accounting differs')
        counts[row['partition'] + '_games'] += 1
        counts[row['partition'] + '_choices'] += len(records)
    for partition in ('training', 'validation'):
        require(dataset['partitions'][partition] == dict(games=counts[partition + '_games'], samples=counts[partition + '_choices']), 'Dataset partition totals differ')
    require(counts['training_games'] == (16 if smoke else 1600) and counts['validation_games'] == (4 if smoke else 400), 'Whole-game split differs')
    if not smoke:
        require(set(deck_counts) == set(decks), 'Not all ten decks have heldout choices')
    return dict(counts), held_games, deck_counts, kind_counts


def audit_training(root, parent, parent_sha, counts, held_games, deck_counts, kind_counts, epochs):
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    started, completed = read(root / 'training-started.json'), read(root / 'training-complete.json')
    finite(started, 'training-started'); finite(completed, 'training-complete')
    require(started['parent_sha256'] == completed['parent_sha256'] == parent_sha, 'Training parent differs')
    require(started['dataset_sha256'] == sha(root / 'dataset.json'), 'Training used a different dataset')
    require(started['iterations'] == 0 and started['epochs'] == epochs and started['batch'] == 512 and started['learning_rate'] == .0003, 'Supervised optimizer protocol differs')
    require(started['train_choices'] == counts['training_choices'] and started['holdout_choices'] == counts['validation_choices'], 'Training counts differ')
    require(0 < started['packed_bytes'] <= 1024**3, 'Encoded input limit not respected')
    require(completed['fixed_final_epoch'] == epochs and len(completed['epochs']) == epochs, 'Wrong final epoch')
    require(len(list(root.glob('epoch-*.json'))) == epochs, 'Unexpected epoch artifacts')
    require(started['initial'] == completed['initial'], 'Initial holdout metric changed')
    metric_audit(started['initial'], held_games=held_games, deck_counts=deck_counts, kind_counts=kind_counts)
    steps_per_epoch = math.ceil(counts['training_choices'] / 512)
    for i, row in enumerate(completed['epochs'], 1):
        require(read(root / f'epoch-{i}.json') == row, 'Epoch record differs')
        require(row['epoch'] == i and row['optimizer_iterations'] == i * steps_per_epoch, 'Optimizer step continuity differs')
        metric_audit(row['validation'], held_games=held_games, deck_counts=deck_counts, kind_counts=kind_counts)
    for name, digest in completed['artifacts'].items():
        require(sha(name) == digest, 'Training artifact hash differs')
    final = StandardPolicy.load(root / 'imitation-final.keras').model
    require(type(final) is type(parent) and final.get_config() == parent.get_config(), 'Final architecture changed')
    actor_before = weights_digest(parent.actor.get_weights())
    critic_before = weights_digest(parent.critic.get_weights())
    actor_after = weights_digest(final.actor.get_weights())
    critic_after = weights_digest(final.critic.get_weights())
    require(actor_before == started['actor_before'] == completed['actor_before'], 'Initial actor differs')
    require(actor_after == completed['actor_after'] and actor_after != actor_before, 'Final actor not changed as recorded')
    require(critic_before == critic_after == started['critic_before'] == completed['critic_before'] == completed['critic_after'], 'Critic changed')
    require(all(np.isfinite(v.numpy()).all() for v in final.weights), 'Nonfinite final model')
    with np.load(root / 'supervised-optimizer.npz', allow_pickle=False) as optimizer:
        n = len(final.actor.trainable_variables)
        require(set(optimizer.files) == {f'v{i}' for i in range(2 + 2*n)}, 'Supervised Adam array inventory differs')
        require(all(np.isfinite(optimizer[k]).all() for k in optimizer.files), 'Nonfinite supervised Adam')
        require(int(optimizer['v0']) == epochs * steps_per_epoch, 'Saved Adam iteration differs')
        require(math.isclose(float(optimizer['v1']), .0003, rel_tol=1e-7), 'Saved Adam learning rate differs')
        for i, variable in enumerate(final.actor.trainable_variables):
            require(optimizer[f'v{2+2*i}'].shape == optimizer[f'v{3+2*i}'].shape == tuple(variable.shape), 'Saved Adam slot shape differs')
    rng = np.random.default_rng()
    rng.bit_generator.state = read(root / 'supervised-rng.json')
    return dict(epochs=epochs, optimizer_steps=epochs * steps_per_epoch, critic_exact=True,
                actor_before=actor_before, actor_after=actor_after, initial=completed['initial']['overall'],
                model_before=weights_digest(parent.get_weights()), model_after=weights_digest(final.get_weights()),
                final=completed['epochs'][-1]['validation']['overall'],
                initial_non_pass=completed['initial']['non_pass'], final_non_pass=completed['epochs'][-1]['validation']['non_pass'])


def validate_inference_snapshot(inference, model_hash):
    """Verify the canonical device telemetry emitted by frozen CPU replicas."""
    from patchwork_automaton.neural.devices import canonical_device
    cpu = canonical_device('cpu')
    require(inference['weights_sha256'] == model_hash and type(inference['version']) is int
            and inference['version'] == 0 and inference['device'] == cpu,
            'Evaluation inference model, version, or canonical device differs')
    replicas = inference['replicas']
    require(isinstance(replicas, list) and len(replicas) == 2, 'Evaluation inference replica count differs')
    for replica in replicas:
        require(replica['weights_sha256'] == model_hash and type(replica['version']) is int
                and replica['version'] == 0, 'Evaluation replica model or version differs')
        require(replica['device'] == cpu and replica['visible_gpus'] == [],
                'Evaluation replica is not isolated to CPU')
        variables, outputs = replica['model_variable_devices'], replica['output_placements']
        require(isinstance(variables, list) and variables
                and all(isinstance(v, str) and v.endswith('/device:CPU:0') for v in variables),
                'Evaluation model variable placement differs')
        require(isinstance(outputs, dict) and 'logits' in outputs
                and all(isinstance(v, str) and v.endswith('/device:CPU:0') for v in outputs.values()),
                'Evaluation output placement differs')


def audit_evaluation(root, decks, seed, smoke, model_hashes):
    expected = expected_schedule(decks, seed, smoke=smoke, evaluation=True)
    results = {}
    scores = {}
    telemetry = {'worker_cpu_seconds', 'worker_inference_seconds', 'worker_inference_requests', 'worker_pid'}
    for stage in ('initial', 'final'):
        folder = root / ('evaluation-' + stage)
        require(read(folder / 'schedule.json') == expected, 'Evaluation schedule differs')
        require(len(list((folder / 'outcomes').glob('game-*.json'))) == len(expected), 'Evaluation outcome count differs')
        require(len(list((folder / 'handoffs').glob('game-*.json'))) == len(expected), 'Evaluation handoff count differs')
        published = read(folder / 'result.json')
        inference = published['inference']
        validate_inference_snapshot(inference, model_hashes[stage])
        rows = []
        for planned in expected:
            name = f"game-{planned['index']}.json"
            row = read(folder / 'outcomes' / name)
            require(all(row.get(k) == v for k, v in planned.items()), 'Evaluation identity differs')
            require(row.get('behavior_version') == 0 and row['trajectories'] == [], 'Evaluation state/version differs')
            require(row['status'] in ('win', 'loss', 'draw') and row['winner_seat'] in (None, 0, 1), 'Invalid evaluation outcome')
            require(row['draw'] is (row['winner_seat'] is None) and row['learner_won'] is (row['winner_seat'] == row['learner_seat']), 'Evaluation focal outcome differs')
            require(row['status'] == ('draw' if row['draw'] else 'win' if row['winner_seat'] == 0 else 'loss'), 'Evaluation outcome status differs')
            handoff = read(folder / 'handoffs' / name)
            payload = json.dumps(handoff['row'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            require(hashlib.sha256(payload).hexdigest() == handoff['sha256'], 'Original handoff hash differs')
            require({k:v for k,v in row.items() if k not in telemetry} == handoff['row'], 'Original handoff gameplay differs')
            if row.get('adjudicated'):
                require(row.get('reason') in ('wall_clock_timeout', 'turn_limit', 'decision_limit'), 'Unknown evaluation adjudication')
                require((folder / 'diagnostics').is_dir(), 'Missing evaluation diagnostics')
            finite(row, 'evaluation-row')
            rows.append(row)
        require(published['games'] == rows, 'Evaluation summary uses different games')
        recomputed = summary(rows)
        for key in ('games', 'wins', 'losses', 'draws', 'score', 'score_ci95'):
            require(published['overall'][key] == recomputed[key], 'Evaluation aggregate differs')
        results[stage] = recomputed
        scores[stage] = np.asarray([r['learner_won'] + .5*r['draw'] for r in rows])
    difference = scores['final'] - scores['initial']
    # Paired-seed bootstrap resamples complete games, not individual decisions.
    rng = np.random.default_rng(762611060000)
    boot = np.mean(difference[rng.integers(0, len(difference), (4000, len(difference)))], axis=1)
    results['paired_score_difference'] = dict(mean=float(difference.mean()),
        bootstrap_ci95=np.quantile(boot, [.025, .975]).tolist(), resamples=4000,
        method='Paired whole-game percentile bootstrap; fixed checkpoints and same teacher/seed schedule')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch)
    base = Path(launch['output'])
    selected = Path(launch.get('results_directory', 'results-v1'))
    if not selected.is_absolute():
        selected = base / selected
    require(selected.parent.resolve() == base.resolve() and selected.name != 'results-v1',
            'Recovery must select a new sibling results directory')
    resolved_failures = audit_resolved_failures(base, selected, launch)
    streaming_inputs = audit_streaming_inputs(base, selected, launch)
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.neural.devices import configure_runtime
    configure_runtime('cpu', hide_gpu=True)
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    decks = list(HARTFORD_DECKS)
    parent_path = base / 'inputs/parent/policy.keras'
    require(sha(parent_path) == launch['parent_policy_sha256'], 'Parent policy changed')
    parent = StandardPolicy.load(parent_path).model
    require(type(parent) is CompactIdentityActorCritic and parent.use_identity and not parent.use_rules, 'Unexpected parent architecture')
    result = dict(status='passed', passed=True, parent_sha256=launch['parent_policy_sha256'],
                  results_directory=str(selected), resolved_failures=resolved_failures,
                  streaming_inputs=streaming_inputs, runs={})
    for folder, smoke, seed, eval_seed in [('acceptance-v1', True, 742611060000, 752611060000), (selected.name, False, 722611060000, 732611060000)]:
        root = base / folder
        require(not list(root.rglob('*failure.json')), 'Selected run has an unresolved failure')
        counts, held_games, deck_counts, kind_counts = audit_dataset(root, decks, seed, smoke)
        training = audit_training(root, parent, launch['parent_policy_sha256'], counts, held_games, deck_counts, kind_counts, 1 if smoke else 5)
        evaluation = audit_evaluation(root, decks, eval_seed, smoke,
                                      dict(initial=training['model_before'], final=training['model_after']))
        result['runs'][folder] = dict(dataset=counts, heldout_decks=sorted(deck_counts), training=training, evaluation=evaluation)
    target = base / launch.get('results_audit', 'results-streaming-audit.json')
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if target.exists():
        require(target.read_text() == text, 'Completed results audit changed')
    else:
        with target.open('x') as stream:
            stream.write(text)
    print(json.dumps(dict(passed=True, output=str(target), sha256=sha(target))))


if __name__ == '__main__':
    main()
