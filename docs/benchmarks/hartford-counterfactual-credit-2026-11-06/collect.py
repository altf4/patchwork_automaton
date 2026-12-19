"""Bounded, private-input paired-action diagnostic; no training or native edits.

An opaque full-state clone is coordinator state, never an inference input.
Conditional continuation values vary policy RNG; hidden cards/library/engine RNG
are fixed at a root. All generated identities are fixed before their outcomes.
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import sys
import threading
import time
import traceback
from types import SimpleNamespace

VERSION = 'hartford-counterfactual-credit-collection-v1'
STRATEGIC_KINDS = frozenset(('AnnounceCast', 'BeginCast', 'Cast', 'AnnounceActivate',
                           'BeginActivate', 'Activate', 'Attack', 'Block'))
BANKS = ('discovery', 'validation')
PHASES = {'collect': dict(roots=200, replicates=16, root_seed=802611060000,
                         policy_seed=832611060000, continuation_seed=822611060000),
          'acceptance': dict(roots=10, replicates=2, root_seed=812611060000,
                            policy_seed=862611060000, continuation_seed=852611060000)}
GAME_SECONDS = 20.0
MAX_TURNS = 50
MAX_DECISIONS = 6000


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_bytes_once(path, payload):
    """Fsync before atomic publication; never replace an existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing immutable artifact differs: {path}')
        return
    temporary = path.with_name(path.name + f'.pending-{os.getpid()}')
    with temporary.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f'Concurrent artifact differs: {path}')
    finally:
        temporary.unlink()
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_once(path, value):
    write_bytes_once(path, canonical(value) + b'\n')


def progress(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temporary.write_bytes(canonical(value) + b'\n')
    os.replace(temporary, path)


def freeze_evidence(directory):
    directory = Path(directory)
    path = directory / 'evidence.json'
    if path.exists():
        evidence = json.loads(path.read_text())
        for name, expected in evidence['files'].items():
            if sha256(directory / name) != expected:
                raise ValueError(f'Preserved attempt evidence changed: {directory / name}')
        return evidence
    names = ('attempt.json', 'progress.json', 'python-stack.txt', 'setup-proof.json', 'root.json',
             'outcome.json', 'private-view.json', 'encoded.pkl')
    evidence = dict(files={name: sha256(directory / name) for name in names
                           if (directory / name).exists()})
    write_once(path, evidence)
    return evidence


def audit_dataset(dataset_path, spec, acceptance=False):
    """Read-only audit. Never runs inference, games, replay or fitting."""
    import math
    dataset_path = Path(dataset_path).resolve()
    directory = dataset_path.parent
    data = json.loads(dataset_path.read_text())
    phase = 'acceptance' if acceptance else 'collect'
    planned = schedule(spec['deck_ids'], phase)
    if (data.get('version') != VERSION or data.get('phase') != phase
            or data.get('schedule_sha256') != digest(planned)
            or data.get('parent_policy_sha256') != spec['parent_policy_sha256']):
        raise ValueError('Dataset protocol or model provenance differs')
    saved_plan = json.loads((directory / 'schedule.json').read_text())
    if saved_plan['schedule'] != planned or saved_plan['schedule_sha256'] != digest(planned):
        raise ValueError('Saved root schedule differs')
    roots = data['roots']
    if len(roots) != len(planned) or data['root_attempts'] != len(planned):
        raise ValueError('Missing or additional root attempts')
    expected_outcomes = set()
    expected_attempts = set()
    natural = selected = count = 0
    if list(directory.glob('**/*failure*.json')):
        raise ValueError('Unresolved collection failure evidence is present')
    for root, row in zip(roots, planned):
        if any(root.get(k) != v for k, v in row.items()):
            raise ValueError('Root ordering or fixed schedule differs')
        root_path = directory / 'roots' / row['root_id'] / 'root.json'
        if Path(root['root_json_path']) != root_path or sha256(root_path) != root['root_json_sha256']:
            raise ValueError('Root record path/hash differs')
        saved = json.loads(root_path.read_text())
        if any(root.get(k) != v for k, v in saved.items()):
            raise ValueError('Dataset root differs from durable root record')
        evidence_path = root_path.parent / 'evidence.json'
        if not evidence_path.exists():
            raise ValueError('Missing preserved root evidence')
        evidence = json.loads(evidence_path.read_text())
        for name, expected in evidence['files'].items():
            if Path(name).name != name or sha256(root_path.parent / name) != expected:
                raise ValueError('Root attempt evidence differs')
        expected_attempts.add(root_path.parent / 'attempt.json')
        if json.loads((root_path.parent / 'attempt.json').read_text())['identity'] != row:
            raise ValueError('Original root attempt identity differs')
        if root['status'] == 'no_root':
            if root['outcomes'] != {bank: [] for bank in BANKS} or root['outcome_sha256']:
                raise ValueError('Missing-root attempt acquired continuations')
            if root['reason'] not in ('terminal_before_root', 'turn_limit', 'decision_limit', 'wall_clock_timeout'):
                raise ValueError('Unexpected missing-root reason')
            continue
        if root['status'] != 'selected':
            raise ValueError('Unresolved root attempt')
        selected += 1
        actions = root['actions']
        if not eligible_root(root['turn'], root['learner_seat'], root['learner_seat'], actions):
            raise ValueError('Root violates fixed observable selection rule')
        if (digest(actions) != root['action_sha256']
                or [digest(a) for a in actions] != root['actions_sha256_per_action']
                or len(set(root['actions_sha256_per_action'])) != len(actions)):
            raise ValueError('Incomplete, reordered or duplicate root candidates')
        p = root['pi0']
        if (len(p) != len(actions) or not all(math.isfinite(x) and 0 <= x <= 1 for x in p)
                or abs(sum(p) - 1.) > 1e-10):
            raise ValueError('Invalid complete parent distribution')
        if root['decisions'] != len(root['prefix']):
            raise ValueError('Prefix decision denominator differs')
        for step in root['prefix']:
            if step['candidate_count'] != len(step['candidate_kinds']):
                raise ValueError('Prefix legal-candidate denominator differs')
            kinds = [dict(kind=kind) for kind in step['candidate_kinds']]
            if eligible_root(step['turn'], step['actor'], root['learner_seat'], kinds):
                raise ValueError('A qualifying earlier root was skipped')
        for path_key, hash_key, name in (
                ('encoded_record_path', 'encoded_record_sha256', 'encoded.pkl'),
                ('private_view_path', 'private_view_file_sha256', 'private-view.json')):
            path = root_path.parent / name
            if Path(root[path_key]) != path or sha256(path) != root[hash_key]:
                raise ValueError('Private-only learner artifact differs')
        private = json.loads(Path(root['private_view_path']).read_text())
        if (private['viewer'] != f"P{root['learner_seat']}"
                or digest(private) != root['root_private_view_sha256']
                or root['private_views_sha256'][root['learner_seat']] != digest(private)):
            raise ValueError('Root private-view actor binding differs')
        import numpy as np
        from patchwork_automaton.neural.compact_identity import IdentityDecision
        record = pickle.loads(Path(root['encoded_record_path']).read_bytes())
        if (not isinstance(record, IdentityDecision) or len(record.roles) != len(actions)
                or record.deck != root['deck_index']):
            raise ValueError('Encoded private root/action-index correspondence differs')
        for value in vars(record).values():
            arrays = value if isinstance(value, tuple) else (value,)
            if any(isinstance(a, np.ndarray) and not np.isfinite(a).all() for a in arrays):
                raise ValueError('Nonfinite actor-only encoded root input')
        for name in ('replay', 'fork_independence'):
            path = Path(root[f'{name}_proof_path'])
            if path.parent != root_path.parent or sha256(path) != root[f'{name}_proof_sha256']:
                raise ValueError('Replay/fork proof hash differs')
            proof = json.loads(path.read_text())
            if (proof['root_json_sha256'] != root['root_json_sha256']
                    or proof['private_views_sha256'] != root['private_views_sha256']
                    or proof['action_sha256'] != root['action_sha256']
                    or not proof['private_policy_inputs'] or not proof['reconstruction_exact']):
                raise ValueError('Replay/fork proof admission failed')
            if name == 'fork_independence' and (not proof['parent_unchanged']
                    or proof['completed_continuations'] != len(actions) * 2 * PHASES[phase]['replicates']):
                raise ValueError('Fork parent preservation/count failed')
        root_expected = set()
        for bank in BANKS:
            paths = []
            for replicate in range(PHASES[phase]['replicates']):
                for action_index in range(len(actions)):
                    identity = outcome_identity(root, phase, bank, action_index, replicate)
                    path = root_path.parent / bank / f'action-{action_index}' / f'rep-{replicate:02d}' / 'outcome.json'
                    paths.append(str(path))
                    root_expected.add(str(path))
                    expected_outcomes.add(path)
                    expected_attempts.add(path.parent / 'attempt.json')
                    if sha256(path) != root['outcome_sha256'].get(str(path)):
                        raise ValueError('Continuation outcome hash differs')
                    outcome = validate_outcome(json.loads(path.read_text()), identity)
                    if json.loads((path.parent / 'attempt.json').read_text())['identity'] != identity:
                        raise ValueError('Original continuation attempt identity differs')
                    count += 1
                    natural += not outcome['adjudicated']
                    setup_path = path.parent / 'setup-proof.json'
                    setup = json.loads(setup_path.read_text())
                    if (setup['root_json_sha256'] != root['root_json_sha256']
                            or setup['private_views_sha256'] != root['private_views_sha256']
                            or setup['action_sha256'] != root['action_sha256']
                            or not setup['reconstruction_exact'] or not setup['fork_view_exact']
                            or not setup['private_policy_inputs']):
                        raise ValueError('Continuation private replay/fork setup proof differs')
                    if outcome['reason'] != 'wall_clock_timeout' and outcome.get('parent_unchanged') is not True:
                        raise ValueError('Completed branch omitted native parent preservation check')
                    if outcome['adjudicated'] and (outcome.get('diagnostics') != str(path.parent)
                            or not (path.parent / 'progress.json').is_file()):
                        raise ValueError('Adjudication omitted durable progress diagnostics')
                    evidence = json.loads((path.parent / 'evidence.json').read_text())
                    if not {'attempt.json', 'progress.json', 'python-stack.txt', 'setup-proof.json', 'outcome.json'} <= set(evidence['files']):
                        raise ValueError('Continuation preservation evidence is incomplete')
                    for name, expected in evidence['files'].items():
                        if Path(name).name != name or sha256(path.parent / name) != expected:
                            raise ValueError('Continuation attempt diagnostics changed')
            if root['outcomes'][bank] != paths:
                raise ValueError('Continuation bank is missing, reordered or contains extra identities')
        if set(root['outcome_sha256']) != root_expected:
            raise ValueError('Additional or missing per-root outcome hash')
        replay = json.loads(Path(root['replay_proof_path']).read_text())
        expected_setup = {str(Path(path).parent / 'setup-proof.json') for path in root_expected}
        if set(replay['setup_proof_hashes']) != expected_setup:
            raise ValueError('Per-continuation replay proof inventory differs')
        for path, expected in replay['setup_proof_hashes'].items():
            if sha256(path) != expected:
                raise ValueError('Per-continuation replay proof changed')
    if set(directory.glob('roots/**/outcome.json')) != expected_outcomes:
        raise ValueError('Unselected or unaccounted continuation outcomes present')
    if set(directory.glob('roots/**/attempt.json')) != expected_attempts:
        raise ValueError('Unaccounted original attempted identity present')
    if set(directory.glob('roots/*/root.json')) != {directory / 'roots' / r['root_id'] / 'root.json' for r in planned}:
        raise ValueError('Additional or missing root records present')
    if count != data['continuation_count'] or selected != data['selected_roots']:
        raise ValueError('Dataset completion totals differ')
    if count > (160 if acceptance else 25600):
        raise ValueError('Fixed continuation budget exceeded')
    inference = data['inference']
    states = inference.get('replicas', inference.get('states', []))
    # The precise frozen-service stats schema is validated by its own group on
    # both startup and refresh. Pin the returned weights digest in the dataset.
    if data.get('inference_weights_sha256') != inference.get('weights_sha256'):
        raise ValueError('Inference weight digest differs')
    if not data.get('inference_weights_sha256'):
        raise ValueError('Missing fixed inference weight digest')
    if (inference.get('device') != '/CPU:0' or inference.get('version') != 0
            or not isinstance(states, list) or len(states) != 4):
        raise ValueError('Fixed four-CPU-replica inference admission differs')
    for state in states if isinstance(states, list) else []:
        if isinstance(state, dict) and state.get('weights_sha256') != data['inference_weights_sha256']:
            raise ValueError('Inference replica weights differ')
    if acceptance and (selected < 8 or count == 0 or natural / count < .75):
        raise ValueError('Acceptance requires eight roots and 75% natural terminal continuations')
    return dict(status='passed', phase=phase, root_attempts=len(roots), selected_roots=selected,
                continuation_count=count, natural_terminal=count and natural / count,
                dataset_sha256=sha256(dataset_path), schedule_sha256=digest(planned))


def _phase(phase):
    if phase not in PHASES:
        raise ValueError('Unknown collection phase')
    return PHASES[phase]


def schedule(deck_ids, phase):
    cfg = _phase(phase)
    decks = tuple(deck_ids)
    if len(decks) != 10 or len(set(decks)) != 10 or any(not isinstance(d, str) or not d for d in decks):
        raise ValueError('Exactly ten distinct deck IDs required')
    rows = []
    for index in range(cfg['roots']):
        if phase == 'acceptance':
            a, b, rep = index, (index + 1) % 10, 0
            pair_index = a * 10 + b
        else:
            rep, pair_index = divmod(index, 100)
            a, b = divmod(pair_index, 10)
        seat, start = divmod((pair_index + 2 * rep) % 4, 2)
        seating = [decks[b], decks[b]]
        seating[seat] = decks[a]
        rows.append(dict(index=index, root_id=f'root-{index:04d}', pair_index=pair_index, rep=rep,
            partition='acceptance' if phase == 'acceptance' else 'training' if rep == 0 else 'validation',
            learner_deck=decks[a], opponent_deck=decks[b], deck_index=a,
            learner_seat=seat, starting_player=f'P{start}', decks=seating,
            seed=cfg['root_seed'] + index,
            policy_seeds=[cfg['policy_seed'] + 2 * index + p for p in range(2)]))
    return rows


def continuation_seed(phase, root_index, bank, replicate, seat):
    cfg = _phase(phase)
    if (type(root_index) is not int or not 0 <= root_index < cfg['roots'] or bank not in BANKS
            or type(replicate) is not int or not 0 <= replicate < cfg['replicates']
            or type(seat) is not int or seat not in (0, 1)):
        raise ValueError('Invalid continuation RNG identity')
    return cfg['continuation_seed'] + root_index * 10000 + BANKS.index(bank) * 1000 + replicate * 10 + seat


def eligible_root(turn, actor, learner_seat, actions):
    return (turn >= 5 and actor == learner_seat and 2 <= len(actions) <= 4
            and any(a['kind'] in STRATEGIC_KINDS for a in actions))


def outcome_identity(root, phase, bank, action_index, replicate):
    if type(action_index) is not int or not 0 <= action_index < len(root['actions']):
        raise ValueError('Invalid root action index')
    return dict(root_id=root['root_id'], bank=bank, action_index=action_index, replicate=replicate,
        policy_seeds=[continuation_seed(phase, root['index'], bank, replicate, p) for p in range(2)],
        root_json_sha256=root['root_json_sha256'], action_sha256=digest(root['actions'][action_index]))


def validate_outcome(row, identity):
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError('Continuation identity or provenance mismatch')
    if row.get('status') not in ('win', 'loss', 'draw'):
        raise ValueError('Continuation did not complete')
    if row.get('score') != {'win': 1., 'loss': 0., 'draw': .5}[row['status']]:
        raise ValueError('Continuation score/status mismatch')
    if row.get('reason') not in ('terminal', 'turn_limit', 'decision_limit', 'wall_clock_timeout'):
        raise ValueError('Unknown continuation completion reason')
    if row.get('adjudicated') != (row['reason'] != 'terminal'):
        raise ValueError('Continuation adjudication mismatch')
    if row['adjudicated'] and row['status'] != 'draw':
        raise ValueError('Limit adjudication must be a draw')
    return row


def _plain(value):
    from patchwork_automaton.backends.rustmage import _plain as convert
    return convert(value)


def _view(match, seat):
    from patchwork_automaton.neural.rustmage_observation import learning_observation
    return learning_observation(match, f'P{seat}')


def _views(match):
    return [_view(match, p) for p in range(2)]


def _actor(views):
    actors = [p for p, view in enumerate(views) if view.decision is not None]
    if len(actors) != 1:
        raise ValueError('Expected exactly one private prompted player')
    return actors[0]


def _apply(match, view, action):
    raw = match._raw(view.actor.value)
    updated = match.native_game.act(raw, action)
    match._after_action(updated, view.actor.value, raw['revision'])


def _policies(seeds, batcher):
    from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
    return [StandardInferencePolicy(_worker_model, batcher=batcher, seed=seed, version=0)
            for seed in seeds]


def _choice(policy, view):
    from patchwork_automaton.backends.rustmage import domain_action
    response = policy.act(view).response
    option = next(o for o in view.decision.options if o.id == response.option)
    return _plain(option.constraints['action'] if option.kind == 'finite' else domain_action(option, response.value))


def _predict(policy, view, choices):
    import numpy as np
    from patchwork_automaton.neural.compact_identity import observation
    encoded = policy.encoder.encode(view, choices=choices)
    arrays = observation(encoded.arrays)
    token = view.decision.token
    batch = dict(arrays, memory_in=np.zeros(_worker_model.memory_size, np.float32),
                 advance_memory=np.ones(1, np.float32))
    result = policy.batcher.predict(batch, version=0,
        identity=(token.session, token.game, token.actor), unbatched=True)
    logits = np.asarray(result['logits'])[0].astype(np.float64)
    if logits.shape != (len(choices),) or not np.isfinite(logits).all() or not np.isfinite(result['value']).all():
        raise ValueError('Invalid fixed-policy outputs')
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    return encoded.arrays['_compact'], probabilities.tolist()


def _new_match(row):
    from patchwork_automaton.backends.rustmage import RustMageMatch
    from patchwork_automaton.baselines.standard_decks import standard_deck
    return RustMageMatch(*(standard_deck(d, catalog='hartford') for d in row['decks']),
                         seed=row['seed'], starting_player=row['starting_player'])


def _limit(views, decisions):
    if views[0].turn > MAX_TURNS:
        return 'turn_limit'
    if views[0].terminal:
        return None
    if decisions >= MAX_DECISIONS:
        return 'decision_limit'
    return None


def _terminal(views, learner_seat):
    if not all(view.terminal and view.outcome is not None for view in views):
        raise ValueError('Incomplete terminal outcomes')
    outcomes = [view.outcome for view in views]
    if all(o.draw for o in outcomes):
        return dict(status='draw', score=.5, winner_seat=None)
    winners = [p for p, o in enumerate(outcomes) if o.won]
    if len(winners) != 1 or any(o.draw for o in outcomes):
        raise ValueError('Inconsistent terminal outcomes')
    won = winners[0] == learner_seat
    return dict(status='win' if won else 'loss', score=1. if won else 0., winner_seat=winners[0])


def _root_child(row, directory, batcher, ready):
    directory = Path(directory)
    policies = _policies(row['policy_seeds'], batcher)
    # Python/encoder/native setup is outside the attempted game's deadline.
    with _new_match(row) as match:
        warmup_started = time.monotonic()
        initial_views = _views(match)
        initial_actor = _actor(initial_views)
        initial_choices = policies[initial_actor].encoder.expand_options(initial_views[initial_actor].decision)
        _predict(policies[initial_actor], initial_views[initial_actor], initial_choices)
        warmup_seconds = time.monotonic() - warmup_started
        progress(directory / 'progress.json', dict(decisions=0, turn=initial_views[0].turn,
            final_life=[p.life for p in initial_views[0].players]))
        started = time.monotonic()
        ready.send(('ready', started))
        prefix = []
        while True:
            views = _views(match)
            state = dict(decisions=len(prefix), turn=views[0].turn,
                         final_life=[p.life for p in views[0].players])
            progress(directory / 'progress.json', state)
            reason = _limit(views, len(prefix))
            if reason or views[0].terminal:
                result = dict(row, status='no_root', reason=reason or 'terminal_before_root',
                              prefix=prefix, warmup_seconds=warmup_seconds,
                              elapsed_seconds=time.monotonic() - started, **state)
                write_once(directory / 'root.json', result)
                return result
            actor = _actor(views)
            view = views[actor]
            choices = policies[actor].encoder.expand_options(view.decision)
            actions = [_plain(action) for _, action in choices]
            if eligible_root(view.turn, actor, row['learner_seat'], actions):
                record, pi0 = _predict(policies[actor], view, choices)
                record = replace(record, deck=row['deck_index'])
                encoded_path = directory / 'encoded.pkl'
                write_bytes_once(encoded_path, pickle.dumps(record, protocol=5))
                private_path = directory / 'private-view.json'
                write_once(private_path, _plain(view.native))
                result = dict(row, status='selected', prefix=prefix, actions=actions, pi0=pi0,
                    action_sha256=digest(actions), actions_sha256_per_action=[digest(a) for a in actions],
                    private_views_sha256=[digest(_plain(v.native)) for v in views],
                    root_private_view_sha256=digest(_plain(view.native)),
                    private_view_path=str(private_path.resolve()), private_view_file_sha256=sha256(private_path),
                    encoded_record_path=str(encoded_path.resolve()), encoded_record_sha256=sha256(encoded_path),
                    warmup_seconds=warmup_seconds, elapsed_seconds=time.monotonic() - started, **state)
                write_once(directory / 'root.json', result)
                return result
            action = _choice(policies[actor], view)
            prefix.append(dict(actor=actor, action=action, turn=view.turn,
                candidate_count=len(actions), candidate_kinds=[a['kind'] for a in actions],
                candidate_action_sha256=digest(actions), private_view_sha256=digest(_plain(view.native))))
            _apply(match, view, action)


def reconstruct_root(root):
    """Replay exact concrete prefix, then prove both private views and candidate order."""
    from patchwork_automaton.neural.compact_identity import IdentityEncoder
    match = _new_match(root)
    try:
        for step in root['prefix']:
            views = _views(match)
            actor = _actor(views)
            if actor != step['actor'] or digest(_plain(views[actor].native)) != step['private_view_sha256']:
                raise ValueError('Root action-prefix/private-view replay mismatch')
            _apply(match, views[actor], step['action'])
        views = _views(match)
        if [digest(_plain(v.native)) for v in views] != root['private_views_sha256']:
            raise ValueError('Root private views differ after exact replay')
        actor = _actor(views)
        actions = [_plain(a) for _, a in IdentityEncoder().expand_options(views[actor].decision)]
        if actor != root['learner_seat'] or actions != root['actions'] or digest(actions) != root['action_sha256']:
            raise ValueError('Root replay candidate order differs')
        return match
    except BaseException:
        match.close()
        raise


def _continuation_child(root, identity, directory, batcher, ready, root_match=None):
    setup_started = time.monotonic()
    with reconstruct_root(root) as root_match:
        return _continuation_from_root(root, identity, directory, batcher, ready, root_match, setup_started)


def _continuation_from_root(root, identity, directory, batcher, ready, root_match, setup_started):
    import numpy as np
    directory = Path(directory)
    policies = _policies(identity['policy_seeds'], batcher)
    with root_match.fork() as match:
        views = _views(match)
        if [digest(_plain(v.native)) for v in views] != root['private_views_sha256']:
            raise ValueError('Owned native fork differs from replayed root')
        actor = _actor(views)
        choices = policies[actor].encoder.expand_options(views[actor].decision)
        if [_plain(a) for _, a in choices] != root['actions']:
            raise ValueError('Fork candidate order changed')
        _, pi0 = _predict(policies[actor], views[actor], choices)
        if not np.allclose(pi0, root['pi0'], rtol=5e-6, atol=2e-6):
            raise ValueError('Fixed parent probabilities failed root reproduction')
        setup = dict(root_json_sha256=root['root_json_sha256'],
            private_views_sha256=root['private_views_sha256'], action_sha256=root['action_sha256'],
            prefix_decisions=len(root['prefix']), private_policy_inputs=True, reconstruction_exact=True,
            setup_seconds=time.monotonic() - setup_started, fork_view_exact=True)
        write_once(directory / 'setup-proof.json', setup)
        started = time.monotonic()
        ready.send(('ready', started))  # replay/fork/warmup are excluded.
        decisions = len(root['prefix'])
        progress(directory / 'progress.json', dict(turn=views[0].turn, decisions=decisions,
            prefix_decisions=decisions, final_life=[p.life for p in views[0].players]))
        _apply(match, views[actor], root['actions'][identity['action_index']])
        decisions += 1
        while True:
            views = _views(match)
            state = dict(turn=views[0].turn, decisions=decisions,
                         prefix_decisions=len(root['prefix']), final_life=[p.life for p in views[0].players])
            progress(directory / 'progress.json', state)
            reason = _limit(views, decisions)
            if reason or views[0].terminal:
                outcome = (dict(status='draw', score=.5, winner_seat=None) if reason
                           else _terminal(views, root['learner_seat']))
                result = dict(identity, **outcome, **state, reason=reason or 'terminal',
                    adjudicated=bool(reason), elapsed_seconds=time.monotonic() - started,
                    diagnostics=str(directory.resolve()))
                root_match._invalidate()
                if [digest(_plain(v.native)) for v in _views(root_match)] != root['private_views_sha256']:
                    raise ValueError('Owned native fork mutated its original parent')
                result.update(parent_unchanged=True, setup_seconds=setup['setup_seconds'])
                validate_outcome(result, identity)
                # Commit before native/inference cleanup; parent adopts this if ACK is lost.
                write_once(directory / 'outcome.json', result)
                return result
            actor = _actor(views)
            _apply(match, views[actor], _choice(policies[actor], views[actor]))
            decisions += 1


def _child_entry(kind, payload, directory, request, ready, root_match, close_in_child=()):
    import faulthandler
    from patchwork_automaton.rl.rustmage_processes import _RemoteInference
    # Never use or retain the supervisor's persistent inference transport here.
    _worker_batcher.connection.close()
    # A fork inherits both ends of every newly created pipe. Closing unused
    # supervisor ends here is necessary for an invalid local request to produce
    # prompt EOF at the child instead of waiting for the child deadline.
    for connection in close_in_child:
        connection.close()
    with (Path(directory) / 'python-stack.txt').open('w') as trace:
        faulthandler.register(signal.SIGUSR1, file=trace, all_threads=True)
        try:
            client = _RemoteInference(request)
            result = (_root_child(payload, directory, client, ready) if kind == 'root'
                      else _continuation_child(payload['root'], payload['identity'], directory,
                                               client, ready, root_match))
            ready.send(('complete', result))
        except BaseException:
            error = dict(kind=kind, error=traceback.format_exc())
            write_once(Path(directory) / 'failure.json', error)
            try:
                ready.send(('error', error))
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            request.close()
            ready.close()


def _relay(local, stopping, errors):
    """Disposable child pipe; only this supervisor owns the persistent service pipe.

    Child termination cannot leave partial frames in the service connection. The
    relay drains its outstanding request before the next single-threaded fork.
    """
    # The frozen transport uses six-field, request-ID-correlated envelopes and
    # bounded full-frame IO. Reuse its bridge rather than duplicate its private
    # wire format. Each disposable child has its own local session/sequence;
    # the worker-owned client maintains a separate uninterrupted upstream one.
    from patchwork_automaton.neural.inference_processes import bridge_requests

    class CheckedUpstream:
        def predict(self, batch, *, version, identity, unbatched=False):
            try:
                return _worker_batcher.predict(batch, version=version,
                    identity=identity, unbatched=unbatched)
            except BaseException:
                errors.append(traceback.format_exc())
                raise

    try:
        bridge_requests(local, CheckedUpstream(), stopping)
    except BaseException:
        errors.append(traceback.format_exc())
        _worker_batcher.invalidate()
    finally:
        local.close()


def _supervise(kind, payload, directory, root_match=None):
    if 'tensorflow' in sys.modules or threading.active_count() != 1:
        raise RuntimeError('Native supervisor must be single-threaded and TensorFlow-free before fork')
    directory = Path(directory)
    committed = directory / ('root.json' if kind == 'root' else 'outcome.json')
    if committed.exists():
        return json.loads(committed.read_text())
    if (directory / 'attempt.json').exists():
        raise RuntimeError(f'Unresolved original attempt retained; targeted recovery required: {directory}')
    directory.mkdir(parents=True, exist_ok=True)
    write_once(directory / 'attempt.json', dict(kind=kind,
        identity=payload if kind == 'root' else payload['identity'], started_unix=time.time()))
    context = mp.get_context('fork')
    relay_end, child_request = context.Pipe()
    parent_ready, child_ready = context.Pipe(duplex=False)
    process = context.Process(target=_child_entry,
        args=(kind, payload, str(directory), child_request, child_ready, root_match,
              (relay_end, parent_ready)))
    stopping = threading.Event()
    errors = []
    process.start()
    child_request.close()
    child_ready.close()
    relay = threading.Thread(target=_relay, args=(relay_end, stopping, errors))
    relay.start()
    started = None
    try:
        if not parent_ready.poll(120):
            raise RuntimeError('Root/fork setup or policy warmup exceeded 120 seconds')
        try:
            message = parent_ready.recv()
        except EOFError as error:
            raise RuntimeError('Native child exited during setup') from error
        if not isinstance(message, tuple) or len(message) != 2 or message[0] != 'ready':
            raise RuntimeError(f'Native child failed before ready: {message}')
        started = message[1]
        if parent_ready.poll(max(0., GAME_SECONDS - (time.monotonic() - started))):
            try:
                message = parent_ready.recv()
            except EOFError:
                message = None
            if committed.exists():
                return json.loads(committed.read_text())
            raise RuntimeError(f'Native child exited without a durable completed result: {message}')
        # Success publication wins a concurrent deadline; never replay it.
        if committed.exists():
            return json.loads(committed.read_text())
        if process.is_alive():
            os.kill(process.pid, signal.SIGUSR1)
            process.terminate()
        process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)
        if committed.exists():
            return json.loads(committed.read_text())
        if (directory / 'failure.json').exists():
            raise RuntimeError((directory / 'failure.json').read_text())
        state = json.loads((directory / 'progress.json').read_text()) if (directory / 'progress.json').exists() else {}
        if kind == 'root':
            result = dict(payload, status='no_root', reason='wall_clock_timeout', adjudicated=True,
                          elapsed_seconds=time.monotonic() - started, timeout_seconds=GAME_SECONDS, **state)
        else:
            result = dict(payload['identity'], status='draw', score=.5, winner_seat=None,
                          reason='wall_clock_timeout', adjudicated=True,
                          elapsed_seconds=time.monotonic() - started, timeout_seconds=GAME_SECONDS, **state)
            validate_outcome(result, payload['identity'])
        result['diagnostics'] = str(directory.resolve())
        write_once(committed, result)
        return result
    except BaseException:
        # A supervisor fault never turns into an ordinary deadline draw.
        failure_path = directory / 'supervisor-failure.json'
        if not failure_path.exists():
            write_once(failure_path, dict(error=traceback.format_exc()))
        raise
    finally:
        # Durable result is already on disk even if cleanup fails.
        if process.is_alive():
            process.terminate()
            process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)
        stopping.set()
        relay.join(125)
        parent_ready.close()
        relay_end.close()
        if relay.is_alive():
            raise RuntimeError('Inference relay could not drain safely; stop before another game')
        if errors:
            write_once(directory / 'inference-failure.json', dict(errors=errors))
            raise RuntimeError('Inference service failure retained; completed gameplay remains committed')
        if (directory / 'failure.json').exists():
            raise RuntimeError('Native child failure retained; any durable completed gameplay remains committed')


def _initialize_worker(connections, counter, metadata, stop):
    global _worker_model, _worker_batcher, _worker_stop
    _worker_stop = stop
    from patchwork_automaton.rl.rustmage_processes import _RemoteInference
    if not all(hasattr(_RemoteInference, name) for name in ('reset', 'invalidate')):
        raise RuntimeError('Collector requires the pinned correlated inference transport')
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if index >= len(connections):
        raise RuntimeError('Unexpected replacement worker')
    _worker_model = SimpleNamespace(**metadata)
    _worker_batcher = _RemoteInference(connections[index])
    for i, connection in enumerate(connections):
        if i != index:
            connection.close()


def _root_job(row, output):
    try:
        if _worker_stop.is_set():
            raise RuntimeError('Collection stopped following another failed identity')
        directory = Path(output) / 'roots' / row['root_id']
        result = _supervise('root', row, directory)
        freeze_evidence(directory)
        if any(result.get(k) != v for k, v in row.items()) or result.get('status') not in ('selected', 'no_root'):
            raise ValueError('Root attempt identity differs from fixed schedule')
        if result['status'] == 'selected':
            for key in ('encoded_record', 'private_view_file'):
                path_key = 'encoded_record_path' if key == 'encoded_record' else 'private_view_path'
                if sha256(result[path_key]) != result[f'{key}_sha256']:
                    raise ValueError('Root artifact changed')
            if digest(result['actions']) != result['action_sha256']:
                raise ValueError('Root candidate ordering changed')
        return dict(result, root_json_path=str((directory / 'root.json').resolve()),
                    root_json_sha256=sha256(directory / 'root.json'))
    except BaseException:
        _worker_stop.set()
        raise


def _continuations_job(root, phase, output):
    result = dict(root, outcomes={bank: [] for bank in BANKS}, outcome_sha256={})
    if root['status'] != 'selected':
        return result
    root_directory = Path(root['root_json_path']).parent
    setup_hashes = {}
    natural_parent_checks = 0
    try:
        for bank in BANKS:
            for replicate in range(PHASES[phase]['replicates']):
                for action_index in range(len(root['actions'])):
                    if _worker_stop.is_set():
                        raise RuntimeError('Collection stopped following another failed identity')
                    identity = outcome_identity(root, phase, bank, action_index, replicate)
                    directory = root_directory / bank / f'action-{action_index}' / f'rep-{replicate:02d}'
                    row = _supervise('continuation', dict(root=root, identity=identity), directory)
                    validate_outcome(row, identity)
                    freeze_evidence(directory)
                    setup = json.loads((directory / 'setup-proof.json').read_text())
                    if (setup['root_json_sha256'] != root['root_json_sha256']
                            or setup['private_views_sha256'] != root['private_views_sha256']
                            or setup['action_sha256'] != root['action_sha256']
                            or not setup['reconstruction_exact'] or not setup['fork_view_exact']):
                        raise ValueError('Continuation setup proof differs from original root')
                    setup_hashes[str((directory / 'setup-proof.json').resolve())] = sha256(directory / 'setup-proof.json')
                    natural_parent_checks += row.get('parent_unchanged') is True
                    path = str((directory / 'outcome.json').resolve())
                    result['outcomes'][bank].append(path)
                    result['outcome_sha256'][path] = sha256(path)
        proof = dict(root_json_sha256=root['root_json_sha256'],
            private_views_sha256=root['private_views_sha256'], action_sha256=root['action_sha256'],
            prefix_decisions=len(root['prefix']), private_policy_inputs=True, reconstruction_exact=True,
            setup_proof_hashes=setup_hashes)
        write_once(root_directory / 'replay-proof.json', proof)
        result['replay_proof_path'] = str((root_directory / 'replay-proof.json').resolve())
        result['replay_proof_sha256'] = sha256(result['replay_proof_path'])
        write_once(root_directory / 'fork-independence-proof.json', dict(proof,
            completed_continuations=sum(len(v) for v in result['outcomes'].values()),
            successful_post_branch_checks=natural_parent_checks,
            interrupted_post_branch_checks=sum(len(v) for v in result['outcomes'].values()) - natural_parent_checks,
            parent_unchanged=True, isolation='independent replay and owned clone in disposable process'))
        result['fork_independence_proof_path'] = str((root_directory / 'fork-independence-proof.json').resolve())
        result['fork_independence_proof_sha256'] = sha256(result['fork_independence_proof_path'])
        return result
    except BaseException:
        _worker_stop.set()
        raise


async def collect(spec, output, phase):
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import InferenceProcessGroup
    from patchwork_automaton.neural.devices import configure_runtime
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = schedule(spec['deck_ids'], phase)
    workers = spec.get('workers', 16)
    replicas = spec.get('inference_replicas', 4)
    if workers != 16 or replicas != 4:
        raise ValueError('Frozen diagnostic allocation is 16 workers and four total CPU replicas')
    checkpoint = Path(spec['parent_checkpoint'])
    model_path = checkpoint / 'policy.keras' if checkpoint.is_dir() else checkpoint
    if sha256(model_path) != spec['parent_policy_sha256']:
        raise ValueError('Parent model hash differs')
    plan = dict(version=VERSION, phase=phase, schedule=rows, schedule_sha256=digest(rows),
        parent_policy_sha256=sha256(model_path), workers=workers, inference_replicas=replicas,
        game_seconds=GAME_SECONDS, max_turns=MAX_TURNS, max_decisions=MAX_DECISIONS,
        continuation_replicates_per_bank=PHASES[phase]['replicates'],
        strategic_kinds=sorted(STRATEGIC_KINDS), protocol='full-hidden-world-conditional; private-policy-inputs')
    write_once(output / 'schedule.json', plan)
    if (output / 'dataset.json').exists():
        audit_dataset(output / 'dataset.json', spec, acceptance=phase == 'acceptance')
        data = json.loads((output / 'dataset.json').read_text())
        if data['schedule_sha256'] != plan['schedule_sha256'] or data['parent_policy_sha256'] != plan['parent_policy_sha256']:
            raise ValueError('Completed dataset provenance differs')
        for root in data['roots']:
            if sha256(root['root_json_path']) != root['root_json_sha256']:
                raise ValueError('Completed root changed')
            for path, expected in root['outcome_sha256'].items():
                if sha256(path) != expected:
                    raise ValueError('Completed continuation changed')
        return data
    configure_runtime('cpu', hide_gpu=True)
    policy = StandardPolicy.load(model_path)
    model = policy.model
    if policy.encoder.allow_concede:
        raise ValueError('The fixed diagnostic requires the parent protocol to exclude voluntary concede')
    if getattr(model, 'input_format', None) != 'sparse-identity-standard-v2':
        raise ValueError('Only fixed memoryless compact identity parent is supported')
    metadata = dict(card_count=model.card_count, memory_size=model.memory_size,
                    feature_spec=dict(model.feature_spec), input_format=model.input_format)
    context = mp.get_context('spawn')
    pairs = [context.Pipe() for _ in range(workers)]
    server, client = [p[0] for p in pairs], [p[1] for p in pairs]
    inference = InferenceProcessGroup(server, replicas=replicas, device='cpu')
    pool = None
    try:
        await inference.start(model, version=0)
        stop = context.Event()
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=context,
            initializer=_initialize_worker, initargs=(client, context.Value('i', 0), metadata, stop))
        loop = asyncio.get_running_loop()
        async def stage(function, jobs):
            semaphore = asyncio.Semaphore(workers)
            failed = asyncio.Event()
            async def one(job):
                async with semaphore:
                    if failed.is_set():
                        return None
                    try:
                        result = await loop.run_in_executor(pool, function, *job)
                        print(json.dumps(dict(phase=phase, task=function.__name__, root_id=result['root_id'],
                                              status=result['status'])), flush=True)
                        return result
                    except BaseException:
                        failed.set()
                        raise
            values = await asyncio.gather(*(one(job) for job in jobs), return_exceptions=True)
            for value in values:
                if isinstance(value, BaseException):
                    raise value
            if any(value is None for value in values):
                raise RuntimeError('Collection stopped after a failed identity')
            return values
        roots = await stage(_root_job, [(row, str(output)) for row in rows])
        roots = await stage(_continuations_job, [(root, phase, str(output)) for root in roots])
        await inference.refresh_stats()
        count = sum(sum(len(paths) for paths in root['outcomes'].values()) for root in roots)
        expected = sum(len(root['actions']) * 2 * PHASES[phase]['replicates']
                       for root in roots if root['status'] == 'selected')
        if count != expected or count > (25600 if phase == 'collect' else 160):
            raise ValueError('Continuation budget/count mismatch')
        data = dict(version=VERSION, phase=phase, roots=roots, root_attempts=len(roots),
                    selected_roots=sum(root['status'] == 'selected' for root in roots),
                    continuation_count=count, schedule_sha256=plan['schedule_sha256'],
                    parent_policy_sha256=plan['parent_policy_sha256'], inference=inference.stats(),
                    inference_weights_sha256=inference.digest)
        write_once(output / 'dataset.json', data)
        audit_dataset(output / 'dataset.json', spec, acceptance=phase == 'acceptance')
        return data
    finally:
        if pool:
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
        await inference.close()
        for connection in server + client:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', required=True, choices=tuple(PHASES))
    args = parser.parse_args()
    try:
        data = asyncio.run(collect(json.loads(Path(args.spec).read_text()), args.output, args.phase))
        print(json.dumps(dict(status='complete', root_attempts=data['root_attempts'],
                              continuations=data['continuation_count'])), flush=True)
    except BaseException:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        failure = output / f'failure-{time.time_ns()}.json'
        write_once(failure, dict(error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
