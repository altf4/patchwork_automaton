"""Whole Standard games for expert recording and fixed-opponent evaluation.

Collection imports no TensorFlow. Each policy receives only its own private
observation, including during mulligans. Inference can use a shared batcher.
"""
import asyncio
from functools import lru_cache
from collections import Counter
from pathlib import Path
import json
import math
import time
import traceback

from ..backends.rustmage import RustMageMatch, domain_action, runtime_observation_schema
from ..baselines.standard import StandardAggro
from ..baselines.standard_decks import standard_deck
from ..neural.rustmage_observation import learning_observation
from ..replay import payment_menu_experiment
from ..replay.autotap_ab import GameMetrics, arm
from ..replay.auto_payment import SOURCES, SpellPaymentController
from ..replay.pre_payment_filter import PrePaymentFilter
from ..replay.spell_witness import SpellCastWitness
from ..replay.backup_events import BackupTracker, counters as backup_counters
from ..replay.combat_declarations import DECLARATIONS, CombatDeclarationGuard
from ..replay.rl_backup_collection import new_game_directory, seal_game, training_seats
from ..replay.staged_priority import DEFAULT_FAILURE_BUDGET, RUNTIME_SCHEMA, StagedPriorityGuard


@lru_cache(maxsize=2)
def _backup_fingerprint(cards):
    from ..replay.hartford_native_features import NativeEncoder
    return NativeEncoder(cards).manifest()['fingerprint']


def _prepare_recording(game, options):
    seats = training_seats(game, options.get('version', 0), output=options.get('output'),
                           record_ppo=options.get('record_ppo', False))
    if not seats:
        return None
    from ..neural.compact_dispatch import ARENA
    if runtime_observation_schema() != RUNTIME_SCHEMA or getattr(options.get('model'), 'input_format', None) != ARENA:
        raise ValueError('Staged self-play requires a schema-227 Hartford model')
    return new_game_directory(game, options['output'])


def _save_game_progress(path, row):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(row))
    temporary.replace(path)


def _play_standard_game_python(game, *, output=None, model=None, batcher=None,
                       learner_seat=None, greedy=False, temperature=1., version=0,
                       opponent_model=None, opponent_batcher=None,
                       opponent_version=None, opponent_sha256=None,
                       opponent_policy_factory=None,
                       max_decisions=6000, max_turns=50, game_timeout=60, progress_path=None,
                       record_ppo=False, staged_failure_budget=DEFAULT_FAILURE_BUDGET, payment_reset_limit=None,
                       combat_declaration_guard=False, block_failure_directory=None, backup_failure_directory=None,
                       rl_backup_directory=None, direct_playback=False):
    """Play through turn 50; resource draws are explicitly adjudicated."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    if type(staged_failure_budget) is not int or staged_failure_budget < 0:
        raise ValueError('Expected a nonnegative staged priority failure budget')
    if payment_reset_limit is not None and (type(payment_reset_limit) is not int or payment_reset_limit < 1):
        raise ValueError('Expected a positive per-attempt payment reset limit')
    if backup_failure_directory is not None and learner_seat not in (0, 1):
        raise ValueError('Backup recording requires a learner seat')
    if block_failure_directory is not None and (not combat_declaration_guard or learner_seat not in (0, 1)):
        raise ValueError('Recording failed block choices requires a guarded neural learner')
    outcome_only = game.get('outcome_only') is True
    outcome_training = outcome_only and game.get('partition') == 'training'
    reward_arm = game.get('intermediate_rewards')
    if reward_arm is not None and not outcome_training:
        raise ValueError('Intermediate rewards require a natural-outcome training partition')
    if outcome_only:
        if any((block_failure_directory, backup_failure_directory, rl_backup_directory, game.get('backup_seats'))):
            raise ValueError('Outcome-only self-play cannot record auxiliary failure supervision')
        if outcome_training and (output is None or not record_ppo):
            raise ValueError('An outcome-only training game requires a trajectory destination')
    elif output is not None or record_ppo or backup_failure_directory or block_failure_directory:
        raise ValueError('This A/B evaluator supports scoring only')

    async def play():
        started = time.monotonic()
        row = dict(game,status='error',decisions=0,trajectories=[],policy_temperature=float(temperature))
        writers, policies, counts = {}, {}, Counter()
        reward_writer = None
        if (game['opponent_kind'] != 'frozen_neural' and 'decklist_modes' not in game) or learner_seat not in (0, 1):
            raise ValueError('Expected two frozen neural players')
        metrics = [GameMetrics(p) for p in range(2)]
        menu = payment_menu_experiment.configuration()
        automatic = arm() == 'on'
        controllers = [SpellPaymentController(automatic=automatic) for p in range(2)]
        witnesses = [SpellCastWitness(f'P{p}', c) for p, c in enumerate(controllers)]
        pre_filters = [PrePaymentFilter() for p in range(2)]
        priority_always_available = SOURCES | {'Pass'}
        audits = [dict(controller=c.report, priority_filter=f.report, cast_witness=w.report, optional_menus=Counter(), priority_selections_checked=0,
                       selected_removed_options=0, priority_options_removed=0, policy_decisions=0,
                       policy_inference_requests=0, automated_dispatches=0, automated_primitives=0,
                       forced_primitives=0, native_rejected_dispatches=0) for c, f, w in zip(controllers, pre_filters, witnesses)]
        row['spell_payment'] = {f'P{p}': audit for p, audit in enumerate(audits)}
        batchers = {learner_seat: batcher, 1 - learner_seat: opponent_batcher}
        row['autotap_ab'] = metrics[learner_seat].report
        row['opponent_autotap_ab'] = metrics[1 - learner_seat].report
        last_turn = None
        staged_guards = None
        combat_guards = {}
        block_recorder = None
        trackers = {}
        aux_seats = game['backup_seats'] if rl_backup_directory is not None else []
        if aux_seats and backup_failure_directory is not None:
            raise ValueError('Use only the training-owned game directory for RL backups')
        try:
            opponent_kind = game.get('opponent_kind', 'scripted')
            if opponent_kind not in ('scripted', 'frozen_neural'):
                raise ValueError('Unknown Standard opponent kind')
            if opponent_kind == 'frozen_neural':
                if learner_seat not in (0, 1) or opponent_model is None or opponent_batcher is None:
                    raise ValueError('Frozen neural opponent requires a learner seat and separate inference')
                if game.get('opponent_checkpoint_sha256') != opponent_sha256 or not opponent_sha256:
                    raise ValueError('Frozen neural opponent checkpoint hash mismatch')
                if game.get('opponent_version') != opponent_version or opponent_version is None:
                    raise ValueError('Frozen neural opponent version mismatch')
            make_script = opponent_policy_factory or StandardAggro
            for player, deck_id in enumerate(game['decks']):
                record_outcome = outcome_training and player == learner_seat
                record_legacy = (not outcome_only and output is not None and record_ppo
                                 and (player == learner_seat or player in aux_seats))
                if record_outcome or record_legacy:
                    from ..neural.rollout_records import TrajectoryWriter
                    path = Path(output) / f"game-{game['index']:06d}-p{player}.pkl.gz"
                    if record_legacy and runtime_observation_schema() == RUNTIME_SCHEMA:
                        from ..neural.rollback_rollouts import RollbackTrajectoryWriter
                        writers[player] = RollbackTrajectoryWriter(path, player)
                        audit = str(writers[player].audit_directory.resolve())
                        row.setdefault('rollback_audit_by_seat', {})[f'P{player}'] = audit
                        if player == learner_seat:
                            row['rollback_audit_directory'] = audit
                    elif record_outcome and reward_arm is not None:
                        from ..replay.intermediate_rewards import IntermediateTrajectoryWriter
                        reward_writer = IntermediateTrajectoryWriter(path, deck_id, player, reward_arm)
                        writers[player] = reward_writer
                    else:
                        writers[player] = TrajectoryWriter(path)
                if player == learner_seat:
                    from ..neural.standard_inference import StandardInferencePolicy as StandardPolicy
                    if block_failure_directory is not None:
                        from ..replay.block_failure_records import BlockFailureRecorder
                        block_recorder = BlockFailureRecorder(block_failure_directory, game, learner_seat)
                    policies[player] = StandardPolicy(model, batcher=batcher,
                        seed=game['seed'] * 2 + player, greedy=greedy, temperature=temperature, version=version,
                        sink=writers.get(player), block_failure_recorder=block_recorder)
                elif opponent_kind == 'frozen_neural':
                    from ..neural.standard_inference import StandardInferencePolicy as StandardPolicy
                    policies[player] = StandardPolicy(opponent_model, batcher=opponent_batcher,
                        seed=game['seed'] * 2 + player, greedy=greedy, temperature=temperature,
                        version=opponent_version, sink=writers.get(player))
                elif not outcome_only and output is not None and not record_ppo:
                    from ..neural.demonstrations import DemonstrationWriter, RecordingExpert
                    from ..neural.standard_features import StandardEncoder
                    writers[player] = DemonstrationWriter(Path(output) / f"game-{game['index']:06d}-p{player}.pkl.gz")
                    policies[player] = RecordingExpert(writers[player], make_script(deck_id), StandardEncoder())
                else:
                    policies[player] = make_script(deck_id)
            match_options = {}
            if 'decklist_modes' in game:
                from ..replay.decklist_experiment import decks_for_game
                decks = decks_for_game(game)
                modes = game['decklist_modes']
                for seat, actor in ((learner_seat, model), (1-learner_seat, opponent_model)):
                    expected = (getattr(actor, 'visibility_mode', None) or 'Control'
                                if seat == learner_seat or opponent_kind == 'frozen_neural' else 'Control')
                    if modes[seat] != expected:
                        raise ValueError('Scheduled visibility differs from the seat policy')
                match_options['decklist_visibility'] = modes
            else:
                decks = [standard_deck(d, catalog=game.get('deck_catalog', 'standard')) for d in game['decks']]
            with RustMageMatch(*decks, **match_options,
                    seed=game['seed'], starting_player=game['starting_player'],
                    proposal_affordability=menu['proposal_affordability'], direct_playback=direct_playback) as match:
                payment_menu_experiment.check_view(match._raw('P0'), menu['proposal_affordability'])
                row['menu_filter'] = menu
                native_error = type(match.native_game).request.__globals__['EngineError']
                while True:
                    views = [learning_observation(match, f'P{p}') for p in range(2)]
                    if reward_writer is not None:
                        reward_writer.observe_frame(views[learner_seat].native)
                    if staged_guards is None:
                        staged_guards = {}
                        if payment_reset_limit is not None and getattr(views[0], 'native', {}).get('schema') != RUNTIME_SCHEMA:
                            raise ValueError('Payment reset limit requires schema 227')
                        if block_recorder is not None and views[0].native['schema'] != RUNTIME_SCHEMA:
                            raise ValueError('Block failure recording requires the staged RustMage runtime')
                        if getattr(views[0], 'native', {}).get('schema') == RUNTIME_SCHEMA:
                            neural = [p for p in range(2) if p == learner_seat or opponent_kind == 'frozen_neural']
                            if staged_failure_budget or payment_reset_limit is not None:
                                staged_guards = {p: StagedPriorityGuard(staged_failure_budget,
                                    payment_reset_limit=payment_reset_limit) for p in neural}
                            if combat_declaration_guard:
                                combat_guards = {p: CombatDeclarationGuard() for p in neural}
                        if backup_failure_directory is not None and views[0].native['schema'] != RUNTIME_SCHEMA:
                            raise ValueError('Backup recording requires RustMage schema 227')
                        if staged_guards:
                            row['staged_priority'] = {f'P{p}': guard.stats for p, guard in staged_guards.items()}
                        if combat_guards:
                            row['combat_declarations'] = {f'P{p}': guard.stats for p, guard in combat_guards.items()}
                    for p, guard in staged_guards.items():
                        guard.observe(views[p].native)
                    new_block_window = False
                    for p, guard in combat_guards.items():
                        if guard.observe(views[p].native):
                            new_block_window = True
                    for player, view in enumerate(views):
                        observe = getattr(policies[player], 'observe', None)
                        if observe:
                            observe(view)
                    metric_change = False
                    for seat, counter in enumerate(metrics):
                        payment_menu_experiment.check_view(views[seat].native, menu['proposal_affordability'])
                        metric_change |= counter.observe(views[seat].native, batchers[seat].requests)
                        controllers[seat].observe(views[seat].native)
                        witnesses[seat].observe(views[seat].native)
                    row.update(turn=views[0].turn, final_life=[p.life for p in views[0].players])
                    if progress_path is not None and (row['decisions'] % 100 == 0 or row['turn'] != last_turn or new_block_window or metric_change):
                        _save_game_progress(progress_path, row)
                    last_turn = row['turn']
                    if row['turn'] > max_turns:
                        row.update(status='draw', reason='turn_limit', adjudicated=True,
                            turn_limit=max_turns, draw=True, winner_seat=None, winner_deck=None)
                        if learner_seat is not None:
                            row.update(learner_seat=learner_seat, learner_won=False)
                        break
                    if views[0].terminal:
                        outcomes = [v.outcome for v in views]
                        if not views[1].terminal or any(o is None for o in outcomes):
                            raise RuntimeError('Missing terminal seat outcome')
                        winners = [p for p, o in enumerate(outcomes) if o.won]
                        draw = all(o.draw for o in outcomes)
                        if not draw and (len(winners) != 1 or outcomes[1 - winners[0]].won is not False):
                            raise RuntimeError('Inconsistent terminal outcomes')
                        winner = None if draw else winners[0]
                        row.update(status='draw' if draw else 'win' if winner == 0 else 'loss',
                            winner_seat=winner, winner_deck=None if draw else game['decks'][winner], draw=draw)
                        if learner_seat is not None:
                            row.update(learner_seat=learner_seat, learner_won=winner == learner_seat)
                        for player, writer in writers.items():
                            provenance = {}
                            if writer is reward_writer:
                                provenance['intermediate_rewards'] = reward_writer.diagnostics()
                            if hasattr(writer, 'publish'):
                                receipt = writer.publish()
                                row.setdefault('rollback_training_by_seat', {})[f'P{player}'] = receipt
                                if player == learner_seat:
                                    row['rollback_training'] = receipt
                                if not writer.count:
                                    continue
                                provenance['rollback_training'] = receipt
                            if not writer.count:
                                raise RuntimeError('Empty expert seat trajectory')
                            row['trajectories'].append(dict(path=str(writer.path.resolve()), samples=writer.count,
                                player=player, deck=game['decks'][player], **provenance))
                        break
                    if time.monotonic() - started >= game_timeout:
                        row.update(status='draw', reason='wall_clock_timeout', adjudicated=True,
                            timeout_seconds=game_timeout, draw=True, winner_seat=None, winner_deck=None)
                        if learner_seat is not None:
                            row.update(learner_seat=learner_seat, learner_won=False)
                        break
                    if row['decisions'] >= max_decisions:
                        row.update(status='cutoff', reason='decision_limit')
                        break
                    actors = [p for p, v in enumerate(views) if v.decision is not None]
                    if len(actors) != 1:
                        raise RuntimeError('Expected exactly one prompted player')
                    player = actors[0]
                    view = views[player]
                    controller = controllers[player]
                    audit = audits[player]
                    payment_menu_experiment.record_optional_menu(view.native, audit['optional_menus'])
                    actions = controller.advance(match, view.native, max_decisions - row['decisions']) if automatic else ()
                    if actions:
                        audit['automated_dispatches'] += 1
                        audit['automated_primitives'] += len(actions)
                        counts.update(f"p{player}:{action['kind']}" for action in actions)
                        row['decisions'] += len(actions)
                        continue
                    for seat, writer in writers.items():
                        if hasattr(writer, 'before_native_decision'):
                            writer.before_native_decision(views[seat].native)
                    guard = staged_guards.get(player)
                    policy_view = guard.restrict(view) if guard is not None else view
                    combat = combat_guards.get(player)
                    forced = None
                    if combat is not None and view.decision.kind in DECLARATIONS:
                        policy_view, forced = combat.prepare(policy_view, match)
                    if forced is None:
                        removed_ids = None
                        native = policy_view.native
                        if menu['python_priority_filter'] and native['decision'] == 'priority' and native.get('attempt') is None:
                            prior_options = policy_view.decision.options
                            policy_view = pre_filters[player].restrict(policy_view)
                            previous_ids = {o.id for o in prior_options}
                            kept_ids = {o.id for o in policy_view.decision.options}
                            if not kept_ids or not kept_ids <= previous_ids:
                                raise RuntimeError('Pre-announcement filter changed native option identities')
                            removed_ids = previous_ids - kept_ids
                            if removed_ids and any(o.id in removed_ids and o.kind == 'finite'
                                   and o.constraints['action']['kind'] in priority_always_available
                                   for o in prior_options):
                                raise RuntimeError('Pre-announcement filter removed Pass or a manual mana action')
                            audit['priority_options_removed'] += len(removed_ids)
                        policy_view = controller.policy_view(policy_view)
                        request_start = batchers[player].requests
                        response = (policies[player].act(policy_view).response
                                    if player == learner_seat or opponent_kind == 'frozen_neural'
                                    else policies[player].choose(policy_view))
                        if removed_ids is not None:
                            audit['priority_selections_checked'] += 1
                            if response.option in removed_ids:
                                audit['selected_removed_options'] += 1
                                raise RuntimeError('Policy selected a filtered-out native priority option')
                        audit['policy_decisions'] += 1
                        audit['policy_inference_requests'] += batchers[player].requests - request_start
                        option = next(o for o in policy_view.decision.options if o.id == response.option)
                        requested = (option.constraints['action'] if option.kind == 'finite'
                                     else domain_action(option, response.value))
                        controller.record_policy(view.native, requested)
                        if combat is not None:
                            option = combat.resolve(view, option)
                    else:
                        audit['forced_primitives'] += 1
                        option = forced
                        requested = option.constraints['action']
                    action = option.constraints['action'] if option.kind == 'finite' else domain_action(option, response.value)
                    # Publish the complete policy sample group before an engine
                    # transition can produce a durable backup receipt.
                    for writer in writers.values():
                        if hasattr(writer,'prepare_native_transition'):
                            writer.prepare_native_transition()
                    raw = match._raw(view.actor.value)
                    try:
                        updated = (match.native_game.step(raw, int(option.id.split(':')[1])) if option.kind == 'finite'
                                   else match.native_game.act(raw, action))
                    except native_error as error:
                        if type(error) is not native_error or error.args != ('engine panic; discard handle',):
                            raise
                        audit['native_rejected_dispatches'] += 1
                        metrics[player].report['learner_inference_requests'] = batchers[player].requests
                        attempted = raw['actions'][int(option.id.split(':')[1])] if option.kind == 'finite' else action
                        row.update(status='draw', draw=True, adjudicated=True, reason='native_engine_panic',
                                   native_outcome=None, winner_seat=None, winner_deck=None, learner_won=False,
                                   native_panic=dict(abi_error=str(error), native_revision=raw['revision'], actor=raw['actor'],
                                                     turn=raw['turn'], step=raw['step'], attempted_action=attempted,
                                                     policy_decision=forced is None))
                        break
                    counts[f"p{player}:{action['kind']}"] += 1
                    match._after_action(updated, view.actor.value, raw['revision'])
                    controller.applied(raw, action, updated)
                    row['decisions'] += 1
                    events = []
                    for seat, tracker in trackers.items():
                        events.extend(tracker.applied(views[seat].native, action, match._raw(f'P{seat}'),
                                                      forced=forced is not None, requested=requested))
                    for seat, writer in writers.items():
                        if hasattr(writer, 'after_native_transition'):
                            writer.after_native_transition(views[seat].native, action, match._raw(f'P{seat}'),
                                events=events, requested=requested, forced=forced is not None,
                                policy_decision=trackers[seat].last_policy_decision)
                    if events and progress_path is not None:
                        _save_game_progress(progress_path, row)
                    if guard is not None:
                        guard.record_start(raw, action, updated)
                    if combat is not None and combat.after_action(raw, action, updated) and progress_path is not None:
                        _save_game_progress(progress_path, row)
                    if block_recorder is not None and player == learner_seat:
                        block_recorder.after_action(raw, action, updated, forced=forced is not None)
                        row['block_failure_examples'] = block_recorder.count
                    if staged_guards and action['kind'] == 'Pass' and raw['decision'] == 'priority':
                        for budget in staged_guards.values():
                            budget.new_window()
        except Exception:
            row.update(status='error', error=traceback.format_exc(), trajectories=[])
        finally:
            for player, writer in writers.items():
                writer.close()
                if outcome_only and (row.get('adjudicated') or row['status'] in ('cutoff', 'error')):
                    writer.path.unlink(missing_ok=True)
                elif row.get('adjudicated') and writer.count and not hasattr(writer, 'publish'):
                    row['trajectories'].append(dict(path=str(writer.path.resolve()), samples=writer.count,
                        player=player, deck=game['decks'][player], partial=True))
            row.update(seconds=time.monotonic() - started, actions=dict(counts))
            if record_ppo and row['status'] in ('win', 'loss', 'draw'):
                for trajectory in row['trajectories']:
                    player = trajectory['player']
                    trajectory.update(reward=0. if row['status']=='draw' else
                        1. if player==row['winner_seat'] else -1.,
                        value_sum=writers[player].value_sum,
                        value_square_sum=writers[player].value_square_sum)
        return row
    return asyncio.run(play())


def playback_mode():
    """Select the legacy or staged bridge through the same playback setting."""
    import os
    default = 'python' if runtime_observation_schema() == RUNTIME_SCHEMA else 'direct'
    mode = os.environ.get('PATCHWORK_STANDARD_PLAYBACK', default)
    if mode not in ('direct', 'python'):
        raise ValueError('PATCHWORK_STANDARD_PLAYBACK must be direct or python')
    return mode


def play_standard_game(game, *, staged_failure_budget=DEFAULT_FAILURE_BUDGET, payment_reset_limit=None,
                       combat_declaration_guard=False, block_failure_directory=None, backup_failure_directory=None, **options):
    seal_here = 'rl_backup_directory' not in options
    if seal_here:
        options['rl_backup_directory'] = _prepare_recording(game, options)
    mode = playback_mode()
    staged = runtime_observation_schema() == RUNTIME_SCHEMA
    if mode == 'python' or staged:
        row = _play_standard_game_python(game, staged_failure_budget=staged_failure_budget, payment_reset_limit=payment_reset_limit,
                                         combat_declaration_guard=combat_declaration_guard,
                                         block_failure_directory=block_failure_directory,
                                         backup_failure_directory=backup_failure_directory,
                                         direct_playback=mode == 'direct', **options)
    else:
        if payment_reset_limit is not None:
            raise ValueError('Payment reset limit requires schema 227 Python playback')
        if combat_declaration_guard or block_failure_directory is not None or backup_failure_directory is not None:
            raise ValueError('Combat declaration guard requires Python playback')
        from .standard_direct import play
        options.pop('rl_backup_directory', None)
        row = play(game, **options)
    row['playback_pipeline'] = mode
    if seal_here and options.get('rl_backup_directory') is not None:
        seal_game(options['rl_backup_directory'], game, row, options.get('version',0),
                  _backup_fingerprint(tuple(options['model'].native_cards)))
    return row


def adjudicate_timeout(game, *, output=None, diagnostics, seconds=60, learner_seat=None,
                       original_result=None, record_ppo=False):
    """Preserve the seed, diagnostic state and readable expert prefix, never replay."""
    import gzip
    import io
    import json
    import pickle
    import shutil
    import zlib
    from ..neural.demonstrations import Demonstration, DemonstrationWriter
    if record_ppo:
        from ..neural.rollout_records import Sample as Record, TrajectoryWriter as Writer
    else:
        Record, Writer = Demonstration, DemonstrationWriter
    directory = Path(diagnostics) / f"game-{game['index']:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    row = dict(game, status='draw', draw=True, adjudicated=True, reason='wall_clock_timeout',
        timeout_seconds=60, seconds=seconds, winner_seat=None, winner_deck=None, trajectories=[])
    state = directory / 'progress.json'
    if state.exists():
        previous = json.loads(state.read_text())
        for name in ('turn', 'decisions', 'final_life', 'staged_priority', 'combat_declarations', 'block_failure_examples', 'backups', 'backups_by_seat', 'rollback_audit_directory', 'rollback_audit_by_seat', 'policy_temperature', 'autotap_ab', 'opponent_autotap_ab', 'spell_payment', 'menu_filter'):
            if name in previous: row[name] = previous[name]
    if original_result is not None:
        (directory / 'original-result.json').write_text(json.dumps(original_result, indent=2)+'\n')
        for name in ('turn', 'decisions', 'final_life', 'staged_priority', 'combat_declarations', 'block_failure_examples', 'backups', 'backups_by_seat', 'rollback_audit_directory', 'rollback_audit_by_seat', 'policy_temperature', 'autotap_ab', 'opponent_autotap_ab', 'spell_payment', 'menu_filter'):
            if name in original_result: row[name] = original_result[name]
    if learner_seat is not None:
        row.update(learner_seat=learner_seat, learner_won=False)
    if (output is not None and not game.get('outcome_only')
            and not (record_ppo and runtime_observation_schema() == RUNTIME_SCHEMA)):
        for player, deck in enumerate(game['decks']):
            if record_ppo and player != learner_seat: continue
            path = Path(output) / f"game-{game['index']:06d}-p{player}.pkl.gz"
            if not path.exists(): continue
            shutil.copy2(path, directory / path.name)
            # A killed writer can have an unfinished gzip member or last pickle.
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            stream = io.BytesIO(decoder.decompress(path.read_bytes()))
            writer = Writer(path)
            try:
                while True:
                    try: record = pickle.load(stream)
                    except (EOFError, pickle.UnpicklingError): break
                    if not isinstance(record, Record):
                        raise ValueError('Unexpected timeout trajectory record')
                    writer.write(record)
            finally: writer.close()
            if writer.count:
                row['trajectories'].append(dict(path=str(path.resolve()), samples=writer.count,
                    player=player, deck=deck, partial=True))
                if record_ppo:
                    row['trajectories'][-1].update(reward=0.,value_sum=writer.value_sum,
                        value_square_sum=writer.value_square_sum)
    row['diagnostics'] = str(directory.resolve())
    (directory / 'adjudication.json').write_text(json.dumps(row, indent=2)+'\n')
    return row


def _isolated_game(connection, game, options, trace_path):
    import faulthandler
    import signal
    with open(trace_path, 'w') as trace:
        faulthandler.register(signal.SIGUSR1, file=trace, all_threads=True)
        try:
            row = play_standard_game(game, **options)
            batcher = options.get('batcher')
            if batcher is not None:
                row.update(game_inference_seconds=batcher.wait_seconds,
                           game_inference_requests=batcher.requests)
            opponent_batcher = options.get('opponent_batcher')
            if game.get('opponent_kind') == 'frozen_neural' and opponent_batcher is not None:
                row.update(opponent_game_inference_seconds=opponent_batcher.wait_seconds,
                           opponent_game_inference_requests=opponent_batcher.requests)
            connection.send(row)
        finally: connection.close()


def timed_standard_game(game, *, diagnostics, game_timeout=60, **options):
    """A TF-free worker supervises a disposable native game with a hard deadline.

    Only fork a single-threaded game worker, never the TensorFlow learner.
    Killing the child also interrupts an engine call that cannot return to Python.
    """
    import json
    import multiprocessing as mp
    import os
    import signal
    import sys
    if 'tensorflow' in sys.modules:
        raise RuntimeError('Native game isolation must run outside TensorFlow')
    if game_timeout <= 0: raise ValueError('Positive wall-clock limit required')
    mode = playback_mode()
    staged = runtime_observation_schema() == RUNTIME_SCHEMA
    if mode == 'direct' and not staged:
        # Load and configure in the single-threaded worker before the game
        # fork; fail before scheduling if the verified bridge is unavailable.
        from ..neural.direct_standard import library
        library()
    directory = Path(diagnostics) / f"game-{game['index']:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    progress = directory / 'progress.json'
    root = _prepare_recording(game, options)
    options = dict(options, progress_path=progress, game_timeout=float('inf'), rl_backup_directory=root)
    context = mp.get_context('fork')
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_isolated_game,
        args=(child, game, options, directory / 'python-stack.txt'))
    started = time.monotonic()
    process.start()
    child.close()
    try:
        if parent.poll(max(0, game_timeout - (time.monotonic() - started))):
            try: row = parent.recv()
            except EOFError:
                raise RuntimeError(f"Game child exited without a result: {game}")
            process.join(1)
            if root is not None:
                seal_game(root,game,row,options.get('version',0),_backup_fingerprint(tuple(options['model'].native_cards)))
            if row.get('adjudicated'):
                row['diagnostics'] = str(directory.resolve())
                (directory / 'adjudication.json').write_text(json.dumps(row, indent=2)+'\n')
            else:
                for path in directory.iterdir(): path.unlink()
                directory.rmdir()
            return row
        os.kill(process.pid, signal.SIGUSR1)
        time.sleep(.02)
        process.terminate()
        process.join(1)
        if process.is_alive(): process.kill(); process.join(1)
        row = adjudicate_timeout(game, output=options.get('output'), diagnostics=diagnostics,
            seconds=time.monotonic() - started, learner_seat=options.get('learner_seat'),
            record_ppo=options.get('record_ppo',False))
        if game.get('outcome_only') is True and game.get('partition') == 'training' and options.get('output') is not None:
            output = Path(options['output'])
            stem = f"game-{game['index']:06d}-p{options['learner_seat']}"
            for suffix in ('.pkl.gz', '.rlt'):
                (output / (stem + suffix)).unlink(missing_ok=True)
        if options.get('combat_declaration_guard') and 'combat_declarations' not in row:
            # A timeout during initialization precedes the first observed window.
            seats = range(2) if game.get('opponent_kind') == 'frozen_neural' else (options['learner_seat'],)
            row['combat_declarations'] = {f'P{p}': CombatDeclarationGuard().stats for p in seats if p in (0, 1)}
        if staged and options.get('learner_seat') in (0, 1):
            row.setdefault('backups', backup_counters())
            if options.get('backup_failure_directory') is not None:
                from ..replay.backup_failure_records import BackupFailureRecorder
                saved = BackupFailureRecorder(options['backup_failure_directory'], game, options['learner_seat'])
                # Native receipts survive a game worker killed immediately before its progress write.
                stats = backup_counters()
                for path in saved.directory.glob('backup-*.json'):
                    event = json.loads(path.read_bytes())
                    label = int(event['label_file'] is not None)
                    stats['events'] += 1
                    stats['attributed'] += label
                    for key, value in [('by_family', event['family']), ('by_cause', event['cause'])]:
                        stats[key][value] = stats[key].get(value, 0) + 1
                    if label:
                        counts = stats['attributed_by_family']
                        counts[event['family']] = counts.get(event['family'], 0) + 1
                row['backups'] = stats
        if options.get('block_failure_directory') is not None:
            # The final committed example can be newer than the progress snapshot.
            from ..replay.block_failure_records import BlockFailureRecorder
            recorder = BlockFailureRecorder(options['block_failure_directory'], game, options['learner_seat'])
            row['block_failure_examples'] = sum(1 for _ in recorder.directory.glob('revision-*.npz'))
        if root is not None:
            seal_game(root,game,row,options.get('version',0),_backup_fingerprint(tuple(options['model'].native_cards)))
        row['playback_pipeline'] = mode
        row['timeout_seconds'] = game_timeout
        (directory / 'adjudication.json').write_text(json.dumps(row, indent=2)+'\n')
        return row
    finally:
        if process.is_alive(): process.kill(); process.join(1)
        parent.close()


def play_standard_evaluation(*, seed, index, learner_deck, opponent_deck,
                             model, batcher, **options):
    from ..baselines.standard_decks import STANDARD_DECKS
    order = tuple(STANDARD_DECKS)
    pair = sorted((learner_deck, opponent_deck), key=order.index)
    decks = pair if index % 2 == 0 else pair[::-1]
    seat = decks.index(learner_deck) if learner_deck != opponent_deck else index % 2
    game = dict(index=index, seed=seed, pairing=pair, decks=decks,
                starting_player=f'P{(index // 2) % 2}')
    try:
        return timed_standard_game(game, model=model, batcher=batcher, learner_seat=seat, **options)
    finally:
        # Drain a request whose game may have died while inference was in flight.
        # The bridge acknowledges only after preceding responses were sent.
        batcher.connection.send(('reset', seed))
        while True:
            if not batcher.connection.poll(120): raise TimeoutError('Inference reset timed out')
            response = batcher.connection.recv()
            if response == ('reset', seed): break
