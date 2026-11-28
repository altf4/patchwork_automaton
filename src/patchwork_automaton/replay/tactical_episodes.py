"""Sample complete bounded tactical episodes with seat-private Hartford policies."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .cache_hartford_native import digest
from .tactical_learning import actor_menu, actor_view, key, load_actor
from .tactical_setup import Setup, apply_action, replay_setup
from .tactical_dataset import FAMILIES, grade, position_signature, runtime_fingerprint


def policy_move(policy, raw, moves, rng, temperature):
    """Sample the policy conditional on the declared tactical subgame's moves."""
    from .hartford_native_features import pack
    from .hartford_native_model import TensorStore
    def model_logits(encoded):
        batch = TensorStore(pack([encoded.arrays['_compact']])).batch(np.array([0], np.int32))
        return policy.model.actor(batch, training=False).numpy().astype(np.float64) / temperature

    def sample(logits):
        if not np.all(np.isfinite(logits)):
            raise ValueError('Nonfinite tactical rollout logits')
        probabilities = np.exp(logits - np.max(logits))
        return int(rng.choice(len(logits), p=probabilities / probabilities.sum()))

    if moves is None:
        from ..backends.rustmage import domain_action
        from .hartford_native_policy import factored_response
        view, _ = actor_view(raw)

        def choose_amount(encoded):
            # Apply the same subgame restriction as ordinary episode choices
            # if a checkpoint's finite menu also includes concession.
            offered = [i for i, r in enumerate(encoded.responses) if r.option == 'domain:x_choice']
            if not offered:
                raise ValueError('Missing native X amount in the tactical policy menu')
            return offered[sample(model_logits(encoded)[offered])]

        response = factored_response(policy.encoder, view, choose_amount)
        if response is None:
            raise ValueError('Expected the complete factored X decision')
        option = next(o for o in view.decision.options if o.id == response.option)
        return domain_action(option, response.value)
    view, choices = actor_menu(policy.encoder, raw)
    positions = {key(action): i for i, (_, action) in enumerate(choices)}
    if not all(key(move) in positions for move in moves):
        raise ValueError('Tactical episode offered an inaccessible policy move')
    encoded = policy.encoder.encode(view, choices=choices)
    all_logits = model_logits(encoded)
    return moves[sample(all_logits[[positions[key(m)] for m in moves]])]


def sample_combat(game, raw, horizon, max_nodes, select):
    from .tactical_solver import _actions, _past_damage, _payoff
    actor = raw['actor']
    last_turn = raw['turn'] + (horizon == 'return_attack')
    witness = []
    while not raw['outcome'] and not (raw['turn'] == last_turn and _past_damage(raw)):
        if len(witness) >= max_nodes or raw['turn'] > last_turn:
            raise ValueError('Sampled combat exceeded the verified horizon')
        moves = _actions(raw)
        move = moves[0] if len(moves) == 1 else select(raw, moves)
        witness.append(move)
        raw = apply_action(game, raw, move)
    return dict(status='sampled', score=list(_payoff(raw, actor).score), witness=witness, native_outcome=raw['outcome'])


def sample_episode(runtime, puzzle, solver, learner, opponent, trial_seed, temperature):
    family = puzzle['family']
    setup = Setup.from_dict(puzzle['setup'])
    with replay_setup(runtime, setup) as (game, root):
        if position_signature(root) != puzzle['position_signature']:
            raise ValueError('Sampled episode setup differs from recorded position')
        active = root['actor']
        streams = {seat:np.random.default_rng([trial_seed, i]) for i, seat in enumerate(('P0', 'P1'))}
        decisions = Counter()

        def select(raw, moves):
            seat = raw['actor']
            decisions[seat] += 1
            return policy_move(learner if seat == active else opponent, raw, moves, streams[seat], temperature)

        if family == 'combat':
            result = sample_combat(game, root, solver['horizon'], solver['max_nodes'], select)
        elif family in FAMILIES:
            result = grade(family, game, root, **solver, select_action=select, setup=setup, runtime=runtime)
        else:
            return dict(status='unsupported_family')
        if result['status'] != 'sampled':
            return dict(status='ungraded', reason=result.get('reason'))
        reached = tuple(result['score'])
        goal = tuple(puzzle['solution']['score'])
        # A sampled defender may play a suboptimal reply. Report the comparison
        # to minimax as well as the actual objective measured at the horizon.
        return dict(status='sampled', actor=active, objective=puzzle['solution']['objective'],
                    score=reached, minimax_score=goal, attained_minimax_or_better=reached >= goal,
                    native_outcome=result['native_outcome'], failure=result.get('failure'),
                    learner_choices=decisions[active], opponent_choices=sum(decisions.values())-decisions[active],
                    selected_actions=len(result['witness']))


def evaluate(manifest_path, runtime, learner_path, opponent_path, learner_sha, opponent_sha,
             output, partition, repetitions, seed, temperature, limit):
    if repetitions < 1 or (limit is not None and limit < 1) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive repetition count, limit and temperature required')
    if manifest_path.is_dir():
        manifest_path = manifest_path / 'manifest.json'
    info = json.loads(manifest_path.read_bytes())
    runtime = runtime.resolve(strict=True)
    if runtime_fingerprint(runtime) != info['runtime']:
        raise ValueError('Native runtime differs from puzzle generation')
    source = (manifest_path.parent / info['records_file']).resolve(strict=True)
    if not source.is_relative_to(manifest_path.parent.resolve()) or digest(source) != info['records_sha256']:
        raise ValueError('Puzzle corpus checksum or location differs')
    learner = load_actor(learner_path, learner_sha, runtime)
    opponent = learner if learner_sha == opponent_sha and learner_path == opponent_path else load_actor(
        opponent_path, opponent_sha, runtime)
    counts = Counter()
    seen = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp) / 'episodes.jsonl'
        with source.open() as puzzles, partial.open('w') as sink:
            for line in puzzles:
                puzzle = json.loads(line)
                if puzzle['partition'] != partition:
                    continue
                if limit is not None and seen >= limit:
                    break
                seen += 1
                for trial in range(repetitions):
                    stable = json.dumps([seed, puzzle['parent_id'], puzzle['variant'], trial])
                    trial_seed = int.from_bytes(hashlib.sha256(stable.encode()).digest()[:8], 'big')
                    row = sample_episode(runtime, puzzle, info['solver'], learner, opponent, trial_seed, temperature)
                    row.update(parent_id=puzzle['parent_id'], family=puzzle['family'], variant=puzzle['variant'],
                               partition=partition, seed=trial_seed, temperature=temperature,
                               learner_sha256=learner_sha, opponent_sha256=opponent_sha,
                               source_sha256=info['records_sha256'])
                    sink.write(json.dumps(row, allow_nan=False) + '\n')
                    counts[row['status']] += 1
        if not seen:
            raise ValueError(f'No puzzles in requested {partition} partition')
        # Both paths share a filesystem. The exclusive link publishes only complete output.
        import os
        os.link(partial, output)
    return dict(positions=seen, repetitions=repetitions, counts=dict(counts))
