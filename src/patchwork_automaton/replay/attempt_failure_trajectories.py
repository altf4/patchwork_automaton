"""Observed failed attempts as terminal negative-one actor segments.

These records certify the observed failure and the original sampled segment.
They make no assertion that each selection, or the announcement, was illegal.
Each incident contributes one normalized penalty, including repeated resets.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..backends.rustmage import load_binding
from ..baselines.standard_decks import standard_deck
from . import causal_backup as replay
from .backup_failure_records import recovery_action, explicit_reset, _receipt
from .block_failure_records import _persist
from .causal_backup_labels import _audit, _read_decisions, _original_samples, _ordered_subset, _digest, actor_aliases
from .hartford_native_features import PackedBuilder, VERSION
from .runtime_227 import RUNTIME_REVISION, RUNTIME_SCHEMA

FORMAT = 'hartford-observed-failed-attempt-v2'
LEGACY_FORMAT = 'hartford-observed-failed-attempt-v1'


class IncompleteBackupCoverage(ValueError):
    def __init__(self,summary,path):
        self.summary = summary
        self.path = Path(path)
        super().__init__(f"{summary['uncovered_incidents']} native backup incidents lack penalties; "
                         f"inspect {self.path}")


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def incident_key(game_index, seat, attempt_id, committed_revision):
    return (game_index, seat, 'attempt' if attempt_id is not None else 'declaration',
            attempt_id if attempt_id is not None else committed_revision)


def _actual_failure(before, after, event):
    """Check the engine's observed transition, including voluntary native resets."""
    if (before['schema'] != RUNTIME_SCHEMA or after['schema'] != RUNTIME_SCHEMA
            or before['revision'] != event['before_revision']
            or after['revision'] != event['committed_revision']
            or before['actor'] != f"P{event['seat']}"):
        raise ValueError('Observed failure transition differs from original receipt')
    expected = event['evidence'].get('native_outcome') or {}
    if expected.get('outcome') == 'failed':
        if (after.get('last_attempt_outcome') != expected
                or expected.get('player') != f"P{event['seat']}"
                or expected.get('attempt_id') != event['evidence'].get('attempt_id')):
            raise ValueError('Native terminal failure does not match original incident')
        return 'failed'
    if explicit_reset(event):
        witness = event['evidence']['native_reset']
        if (witness['before_decision'] != before['decision']
                or witness['after_decision'] != after['decision']
                or event['recovery_action']['kind'] == 'ResetCostSelection'
                and ((before.get('attempt') or {}).get('attempt_id') != witness['before_attempt_id']
                     or (after.get('attempt') or {}).get('attempt_id') != witness['after_attempt_id'])):
            raise ValueError('Native reset does not match recorded before/after state')
        return 'reset'
    if (event['family'] in ('attack','block') and event['recovery_action']['kind'] in
            ('CancelAttackDeclaration','CancelBlockDeclaration')):
        return 'declaration_cancel'
    raise ValueError('Recorded incident lacks an observed native failure or reset')


def _menu(event, step, sample, native_options):
    evidence = event['evidence']
    snapshots = [s for s in [step.get('policy_decision'),evidence.get('attempt_origin'), *evidence.get('prefix', [])]
                 if s and s['revision'] == step['revision']]
    menu = native_options
    recorded = None
    synthetic_finish = (event['family'] == 'attack' and event['cause'] == 'rejected_finish'
                        and step['revision'] == event['before_revision']
                        and step['requested'] == {'kind':'FinishAttackers'}
                        and step['action'] == {'kind':'CancelAttackDeclaration'})
    if step['requested'] != step['action'] and not synthetic_finish:
        return None
    for snapshot in snapshots:
        if (snapshot.get('factors') or snapshot.get('forced')
                or snapshot['actor'] != step['actor'] or snapshot['decision'] != step['decision']
                or snapshot['requested'] != step['requested'] or snapshot['action'] != step['action']):
            return None
        saved = snapshot.get('options')
        if saved is not None:
            # Combat can expose a synthetic rejected Finish. Only its actual
            # original policy menu may contain that extra option.
            if ((recorded is not None and recorded != saved) or not _ordered_subset(saved,native_options)
                    and not (synthetic_finish and step['requested'] in saved)):
                return None
            menu = saved
            recorded = saved
    mask = np.asarray(sample.arrays['candidate_mask'])
    record = sample.arrays.get('_compact')
    if (record is None or record.input_format != VERSION or len(menu) < 2
            or mask.shape != (len(menu),) or not mask.all()
            or np.shape(sample.log_probs) != mask.shape or not 0 <= sample.action < len(menu)
            or menu[sample.action] != step['requested'] or len(record.roles) != len(menu)
            or not np.isfinite(sample.log_probs).all()
            or not np.isclose(np.exp(sample.log_probs).sum(),1.,atol=1e-5)):
        return None
    return menu


def replay_sampled_factors(raw, step, samples, event, *, options=None):
    """Recover the original numeric factors by traversing the native action domain.

    Every sampled index comes from the immutable behavior stream. The existing
    policy domain traversal assembles the final engine action again, including
    decimal digits and already selected payment colors. No model is invoked.
    """
    from ..backends.rustmage import action_options, domain_action, _plain
    from .hartford_native_policy import factored_response

    evidence = event['evidence']
    snapshots = [s for s in [step.get('policy_decision'),evidence.get('attempt_origin'),*evidence.get('prefix',[])]
                 if s and s['revision'] == step['revision']]
    recorded = None
    for snapshot in snapshots:
        if (snapshot['actor'] != step['actor'] or snapshot['decision'] != step['decision']
                or snapshot['requested'] != step['requested'] or snapshot['action'] != step['action']):
            raise ValueError('Original factor snapshot differs from native decision')
        factors = snapshot.get('factors')
        if factors:
            if recorded is not None and factors != recorded:
                raise ValueError('Original factor snapshots disagree')
            recorded = factors
    factors = []
    calls = 0
    consumed = 0

    class Encoder:
        allow_concede = False

        def encode(self, obs, *, choices, **extras):
            return SimpleNamespace(choices=choices,extras=extras)

    def select(encoded):
        nonlocal calls, consumed
        native_menu = [_plain(action) for _,action in encoded.choices]
        saved = recorded[calls] if recorded is not None and calls < len(recorded) else None
        calls += 1
        menu = saved['options'] if saved is not None else native_menu
        if saved is not None and not _ordered_subset(menu,native_menu):
            raise ValueError('Recorded numeric factor is absent from native domain')
        if len(menu) == 1:
            if saved is not None and saved['index'] != 0:
                raise ValueError('Forced numeric factor has another selected index')
            return native_menu.index(menu[0])
        if consumed >= len(samples):
            raise ValueError('Numeric traversal needs an unrecorded policy sample')
        sample = samples[consumed]
        if sample is None:
            raise ValueError('Original numeric factor sample is missing')
        index = int(sample.action)
        mask = np.asarray(sample.arrays['candidate_mask'])
        if (mask.shape != (len(menu),) or not mask.all()
                or np.shape(sample.log_probs) != mask.shape
                or not 0 <= index < len(menu) or len(sample.arrays['_compact'].roles) != len(menu)
                or saved is not None and saved['index'] != index
                or not np.isfinite(sample.log_probs).all()
                or not np.isclose(np.exp(sample.log_probs).sum(),1.,atol=1e-5)):
            raise ValueError('Original numeric factor differs from its scored menu')
        factors.append(dict(options=menu,chosen_index=index,action=menu[index],
                            factor_context=encoded.extras))
        consumed += 1
        return native_menu.index(menu[index])

    decision_options = tuple(options) if options is not None else action_options(raw)
    observation = SimpleNamespace(decision=SimpleNamespace(options=decision_options))
    response = factored_response(Encoder(),observation,select)
    if response is None:
        if recorded is not None or len(samples)>1:
            raise ValueError('Recorded numeric factors have no native domain')
        return None
    selected = next(option for option in decision_options if option.id == response.option)
    assembled = domain_action(selected,response.value) if selected.kind != 'finite' else selected.constraints['action']
    if (assembled != step['requested'] or consumed != len(samples)
            or recorded is not None and calls != len(recorded)):
        raise ValueError('Numeric factor traversal does not reproduce the requested native action')
    return factors


def validate_failure(meta, arrays):
    """Validate the independent receipt before any actor optimizer can consume it."""
    steps = meta['steps']
    if (meta['format'] not in (FORMAT,LEGACY_FORMAT) or meta['runtime_revision'] != RUNTIME_REVISION
            or meta['schema'] != RUNTIME_SCHEMA or meta['feature_version'] != VERSION
            or meta['partition'] != 'training' or meta['reward'] != -1.
            or meta['seat'] not in (0,1) or not steps
            or meta['actor'] != f"P{meta['seat']}"
            or meta['outcome'] not in ('failed','reset','declaration_cancel')
            or meta['before_revision'] >= meta['committed_revision']
            or meta['observed_recovery_action']['kind'] == 'Concede'):
        raise ValueError('Invalid observed failed-attempt receipt')
    n = len(steps)
    splits = arrays['action_splits']
    logp = arrays['failure_behavior_log_probs']
    if (np.shape(arrays['failure_old_logp']) != (n,) or np.shape(arrays['failure_weights']) != (n,)
            or len(splits) != n+1 or len(arrays['action']) != n
            or not np.allclose(arrays['failure_weights'],1/n,rtol=0,atol=1e-7)
            or logp.shape != (int(splits[-1]),) or not np.isfinite(logp).all()
            or not np.isfinite(arrays['failure_old_logp']).all()
            or len({(s['revision'],s.get('factor_index',0)) for s in steps}) != n
            or len({s.get('raw_sample_index',i) for i,s in enumerate(steps)}) != n):
        raise ValueError('Invalid failed-attempt tensor dimensions or normalization')
    previous = (-1,-1)
    by_revision = defaultdict(list)
    counts = Counter(s['revision'] for s in steps)
    if meta['format'] == LEGACY_FORMAT and any(count != 1 for count in counts.values()):
        raise ValueError('Legacy failed-attempt observations cannot contain numeric factors')
    for i, step in enumerate(steps):
        start,end = map(int,splits[i:i+2])
        menu,index = step['options'],step['chosen_index']
        factor_index = step.get('factor_index',0)
        factor_count = step.get('factor_count',counts[step['revision']])
        identity = step['revision'],factor_index
        if (not previous < identity or step['revision'] > meta['before_revision']
                or type(factor_index) is not int or type(factor_count) is not int
                or not 0 <= factor_index < factor_count
                or step['actor'] != meta['actor'] or step['forced']
                or recovery_action(step.get('native_action',step['action'])) or len(menu) < 2
                or not 0 <= index < len(menu) or menu[index] != step['action']
                or end-start != len(menu) or int(arrays['action'][i]) != index
                or not np.isclose(np.exp(logp[start:end]).sum(),1.,atol=1e-5)
                or not np.isclose(arrays['failure_old_logp'][i],logp[start+index],atol=1e-7)):
            raise ValueError('Failure segment differs from original selected policy choices')
        source = step.get('sample_source','recorded')
        reconstruction = step.get('reconstruction')
        if source not in ('recorded','reconstructed') or source == 'recorded' and reconstruction is not None:
            raise ValueError('Invalid failed-attempt sample provenance')
        if source == 'reconstructed':
            if (not isinstance(reconstruction,dict)
                    or reconstruction.get('method') != 'native-replay-frozen-actor-v1'
                    or reconstruction.get('sample_source') != source
                    or reconstruction.get('runtime_revision') != RUNTIME_REVISION
                    or reconstruction.get('schema') != RUNTIME_SCHEMA
                    or reconstruction.get('original_revision') != step['revision']
                    or reconstruction.get('raw_sample_index') != step['raw_sample_index']
                    or reconstruction.get('checkpoint_sha256') != meta['source']['learner_checkpoint_sha256']
                    or reconstruction.get('encoder_fingerprint') != meta['encoder_fingerprint']
                    or reconstruction.get('policy_temperature') != meta.get('policy_temperature',.5)
                    or reconstruction.get('menu_sha256') != _digest(menu)
                    or any(reconstruction.get('source_hashes',{}).get(key) != meta['source'][key]
                           for key in ('raw_sha256','decisions_sha256','handoff_sha256','game_manifest_sha256'))
                    or any(not isinstance(reconstruction.get(key),str) or len(reconstruction[key]) != 64
                           for key in ('checkpoint_manifest_sha256','native_state_sha256','packed_sha256'))):
                raise ValueError('Reconstructed sample lacks its native replay and frozen actor provenance')
        previous = identity
        by_revision[step['revision']].append(step)
    for factors in by_revision.values():
        count = len(factors)
        if any(s.get('factor_index',0) != i or s.get('factor_count',count) != count
               or s.get('native_action',s['action']) != factors[0].get('native_action',factors[0]['action'])
               for i,s in enumerate(factors)):
            raise ValueError('Failed attempt omitted or reordered a sampled numeric factor')
    if any(len(bytes.fromhex(meta['source'][k])) != 32 for k in
           ('raw_sha256','decisions_sha256','handoff_sha256','game_manifest_sha256','receipt_sha256',
            'learner_checkpoint_sha256')):
        raise ValueError('Invalid failed-attempt source hash')


def read_failure(path, fingerprint, payload=None):
    import io
    with np.load(path if payload is None else io.BytesIO(payload),allow_pickle=False) as source:
        meta = json.loads(source['event_metadata'].item())
        arrays = {k:source[k] for k in source.files if k != 'event_metadata'}
    if meta['encoder_fingerprint'] != fingerprint:
        raise ValueError('Failure segment encoder fingerprint differs')
    validate_failure(meta,arrays)
    return arrays,meta


def _one_game(args):
    game,signed,entry,directory,output,fingerprint = args
    manifest_path = Path(game['backup_auxiliary']['path'])
    if _sha(manifest_path) != entry['game_manifest_sha256']:
        raise ValueError('Original game backup manifest changed')
    manifest = json.loads(manifest_path.read_bytes())
    unresolved = {(a['seat'], a['attempt_id'] if a['attempt_id'] is not None else a['committed_revisions'][0]):a
                  for a in entry['attempts'] if a['status'] == 'abstained'}
    events = defaultdict(list)
    receipt_directories = {}
    original_label_hashes = {}
    for source in manifest['events']:
        receipt = (manifest_path.parent/source['receipt']).resolve()
        if not receipt.is_relative_to(manifest_path.parent) or _sha(receipt) != source['receipt_sha256']:
            raise ValueError('Original native receipt changed')
        event = json.loads(receipt.read_bytes())
        receipt_directories[event['seat'],event['committed_revision']] = receipt.parent
        original_label_hashes[event['seat'],event['committed_revision']] = source.get('label_sha256')
        identity = event['seat'],event['evidence'].get('attempt_id')
        if identity[1] is None:
            identity = event['seat'],event['committed_revision']
        if identity in unresolved:
            events[identity].append((event,source['receipt_sha256']))
    labels,exclusions = [],[]
    omitted = {key:'missing_native_receipt' for key in unresolved}
    for seat in sorted({key[0] for key in unresolved}):
        audit = _audit(game,seat,directory)
        if audit is None:
            for key in unresolved:
                if key[0] == seat:
                    omitted[key] = 'missing_behavior_audit'
            continue
        chosen_events = {key:min(items,key=lambda item:item[0]['committed_revision'])
                         for key,items in events.items() if key[0] == seat}
        if not chosen_events:
            continue
        interrupted = game.get('reason') == 'wall_clock_timeout'
        timeline = _read_decisions(audit,[pair[0] for pair in chosen_events.values()],interrupted)
        candidates = {}
        by_before = {}
        for key,(event,receipt_sha) in chosen_events.items():
            evidence = event['evidence']
            origin = evidence.get('attempt_origin')
            prefix = evidence.get('prefix') or []
            start = origin['revision'] if origin else min((s['revision'] for s in prefix),default=event['before_revision'])
            # Backups are terminal to this local attempt. Recovery is omitted.
            # Retained mana side effects may be absent from the receipt prefix.
            # Reconstruct the entire actual attempt from the immutable trace.
            steps = [r for r in timeline if start <= r['revision'] <= event['before_revision'] and r['actor'] == f'P{seat}'
                     and not r['forced'] and not recovery_action(r['requested'])
                     and r['raw_sample_range'][1] > r['raw_sample_range'][0]]
            if not steps:
                omitted[key] = 'no_sampled_learner_choices'
                continue
            candidates[key] = (event,receipt_sha,steps)
            by_before[event['before_revision']] = key
        indices = {i for _,_,steps in candidates.values() for r in steps
                   for i in range(*r['raw_sample_range'])}
        samples = _original_samples(audit,indices,interrupted)
        reconstructed = {}
        menus,actual,factor_menus = {},{},{}
        selected_revisions = {r['revision'] for _,_,steps in candidates.values() for r in steps}
        legacy_menus = any(not r.get('policy_decision') for _,_,steps in candidates.values() for r in steps)
        binding = load_binding()
        decks = [[c.name for c in standard_deck(name,catalog=game['deck_catalog']).cards for _ in range(c.quantity)]
                 for name in game['decks']]
        raw_sha,trace_sha = _sha(audit['raw_path']),_sha(audit['decisions_path'])
        sealed = (game.get('rollback_training_by_seat') or {}).get(f'P{seat}')
        if sealed and (sealed['raw_sha256'] != raw_sha or sealed['decisions_sha256'] != trace_sha):
            raise ValueError('Observed failure source differs from sealed native pruning receipt')
        with binding.Game(decks,seed=game['seed'],starting_player=game['starting_player']) as engine:
            state = None
            from .staged_priority import StagedPriorityGuard
            from ..neural.rustmage_observation import learning_observation
            from ..neural.standard_features import expand_standard_options
            from .hartford_native_policy import large
            from ..core import Handle
            guard = StagedPriorityGuard(game.get('staged_failure_budget',5),payment_reset_limit=3)
            for step in timeline:
                state = replay._view(engine,state,step['actor'])
                if not replay._same_decision(state,step) or state['revision'] != step['revision']:
                    raise ValueError('Observed failure replay differs from original native game')
                policy_options = None
                if legacy_menus and 'objects' in state:
                    own = state if state['viewer'] == f'P{seat}' else engine.observe(f'P{seat}')
                    guard.observe(own)
                    if step['actor'] == f'P{seat}':
                        match = SimpleNamespace(session='failed-attempt-audit',
                            handle=Handle('rustmage','game','failed-attempt-audit'),
                            _raw=lambda viewer:state)
                        observation = learning_observation(match,f'P{seat}')
                        policy_options = guard.restrict(observation).decision.options
                if step['revision'] in selected_revisions:
                    if policy_options is not None and not any(large(o) for o in policy_options):
                        menus[step['revision']] = [replay._plain(a) for _,a in
                            expand_standard_options(SimpleNamespace(options=policy_options),limit=2**63-1)]
                    else:
                        menus[step['revision']] = replay._options(state)
                    original_samples = [samples.get(i) for i in range(*step['raw_sample_range'])]
                    source_event,source_receipt_sha,_ = next(item for item in candidates.values() if step in item[2])
                    if (interrupted and len(original_samples) == 1 and original_samples[0] is None):
                        from .reconstructed_failure_samples import reconstruct_sample
                        label = None
                        if source_event.get('causal_revision') == step['revision'] and source_event.get('label_file'):
                            label = receipt_directories[source_event['seat'],source_event['committed_revision']] / source_event['label_file']
                        sample,provenance = reconstruct_sample(state,step,menus[step['revision']],
                            checkpoint=directory.parents[1]/'checkpoints'/f"round-{game['behavior_version']:04d}"/'policy.keras',
                            checkpoint_sha256=game['learner_checkpoint_sha256'],fingerprint=fingerprint,
                            temperature=game.get('policy_temperature',.5),
                            source_label=label,source_label_sha256=original_label_hashes.get(
                                (source_event['seat'],source_event['committed_revision'])) if label is not None else None,
                            source_hashes=dict(raw_sha256=raw_sha,decisions_sha256=trace_sha,handoff_sha256=signed,
                                               game_manifest_sha256=entry['game_manifest_sha256'],
                                               receipt_sha256=source_receipt_sha))
                        index = step['raw_sample_range'][0]
                        samples[index] = sample
                        reconstructed[index] = provenance
                        original_samples = [sample]
                    if any(sample is None for sample in original_samples):
                        factor_menus[step['revision']] = None
                    else:
                        factors = replay_sampled_factors(state,step,original_samples,source_event,
                                                         options=policy_options)
                        if factors is not None:
                            factor_menus[step['revision']] = factors
                following = engine.act(state,step['action'])
                if following['revision'] != step['next_revision']:
                    raise ValueError('Observed failure replay next revision differs')
                key = by_before.get(step['revision'])
                if key is not None:
                    actual[key] = _actual_failure(state,following,candidates[key][0])
                if legacy_menus and 'objects' in state and step['actor'] == f'P{seat}':
                    guard.record_start(state,step['action'],following)
                if step['action']['kind'] == 'Pass' and state['decision'] == 'priority':
                    guard.new_window()
                state = following
        for key,(event,receipt_sha,steps) in candidates.items():
            if key not in actual:
                omitted[key] = 'missing_failure_transition'
                continue
            packed = PackedBuilder()
            stored,old,behavior = [],[],[]
            learnable = False
            for step in steps:
                start,stop = step['raw_sample_range']
                factors = factor_menus.get(step['revision'])
                if factors is None and stop-start == 1:
                    sample = samples.get(start)
                    menu = _menu(event,step,sample,menus.get(step['revision'],[])) if sample is not None else None
                    factors = [dict(options=menu)] if menu is not None else None
                if factors is None or len(factors) != stop-start:
                    continue
                for factor_index,(raw_index,factor) in enumerate(zip(range(start,stop),factors,strict=True)):
                    sample = samples[raw_index]
                    menu = factor['options']
                    packed.append(sample.arrays['_compact'],action=int(sample.action))
                    original = PackedBuilder()
                    original.append(sample.arrays['_compact'],action=int(sample.action))
                    if len(actor_aliases(original.finish(),int(sample.action))) < len(menu)-1:
                        learnable = True
                    stored.append(dict(revision=step['revision'],actor=step['actor'],decision=step['decision'],
                        raw_sample_index=raw_index,options=menu,chosen_index=int(sample.action),
                        action=menu[int(sample.action)],native_action=step['requested'],forced=False,
                        factor_index=factor_index,factor_count=stop-start,
                        factor_context=factor.get('factor_context',{}),
                        sample_source='reconstructed' if raw_index in reconstructed else 'recorded',
                        reconstruction=reconstructed.get(raw_index)))
                    old.append(sample.log_probs[sample.action])
                    behavior.append(np.asarray(sample.log_probs,np.float32))
            if not stored:
                omitted[key] = 'unrecoverable_original_menus'
                continue
            # A complete selected segment is required. Dropping unencoded
            # choices would turn a trajectory penalty into arbitrary blame.
            if len(stored) != sum(s['raw_sample_range'][1]-s['raw_sample_range'][0] for s in steps):
                omitted[key] = 'incomplete_original_segment'
                continue
            if not learnable:
                omitted[key] = 'actor_segment_has_no_distinguishable_choices'
                continue
            file = output/f"game-{game['index']}-p{seat}-attempt-{key[1]}.npz"
            arrays = packed.finish()
            arrays.update(failure_old_logp=np.asarray(old,np.float32),
                          failure_weights=np.full(len(stored),1/len(stored),np.float32),
                          failure_behavior_log_probs=np.concatenate(behavior))
            meta = dict(format=FORMAT,schema=RUNTIME_SCHEMA,runtime_revision=RUNTIME_REVISION,feature_version=VERSION,
                encoder_fingerprint=fingerprint,partition='training',reward=-1.,game_index=game['index'],seed=game['seed'],
                policy_temperature=game.get('policy_temperature',.5),
                seat=seat,actor=f'P{seat}',attempt_id=event['evidence'].get('attempt_id'),family=event['family'],
                before_revision=event['before_revision'],committed_revision=event['committed_revision'],
                outcome=actual[key],observed_recovery_action=event['recovery_action'],steps=stored,
                source=dict(raw_sha256=raw_sha,decisions_sha256=trace_sha,handoff_sha256=signed,
                    game_manifest_sha256=entry['game_manifest_sha256'],receipt_sha256=receipt_sha,
                    learner_checkpoint_sha256=game['learner_checkpoint_sha256'],behavior_version=game['behavior_version']),
                label_file=file.name)
            validate_failure(meta,arrays)
            arrays['event_metadata'] = np.asarray(json.dumps(meta,sort_keys=True,allow_nan=False))
            _persist(file,arrays)
            _receipt(file.with_suffix('.json'),meta)
            labels.append(dict(path=str(file),sha256=_sha(file),receipt_sha256=_sha(file.with_suffix('.json')),
                seed=game['seed'],game_index=game['index'],seat=seat,attempt_id=meta['attempt_id'],family=meta['family'],
                committed_revision=meta['committed_revision'],partition='training',samples=len(stored),
                behavior_version=game['behavior_version'],learner_checkpoint_sha256=game['learner_checkpoint_sha256'],
                game_manifest_sha256=entry['game_manifest_sha256']))
            del omitted[key]
            exclusions.extend(dict(game_index=game['index'],seat=seat,revision=s['revision'],
                                   raw_sample_index=s['raw_sample_index']) for s in stored)
    omissions = [dict(game_index=game['index'],seat=seat,attempt_id=unresolved[seat,identity]['attempt_id'],
                      committed_revisions=unresolved[seat,identity]['committed_revisions'],
                      family=unresolved[seat,identity]['family'],reason=reason)
                 for (seat,identity),reason in sorted(omitted.items())]
    return labels,exclusions,dict(Counter(omitted.values())),omissions


def build_failed_attempts(rows,schedule,version,fingerprint,*,directory,output_directory,causal_summary,workers=8):
    """Recover one negative-one segment per incident without a direct choice label."""
    path = Path(causal_summary['manifest_path'])
    if _sha(path) != causal_summary['manifest_sha256']:
        raise ValueError('Causal incident inventory changed')
    manifest = json.loads(path.read_bytes())
    if causal_summary['counts'] != manifest['summary']['counts']:
        raise ValueError('Causal coverage counts differ from their sealed incident inventory')
    scheduled = {g['index']:g for g in schedule}
    by_index = {g['index']:g for g in rows}
    output = Path(output_directory).resolve()
    output.mkdir(parents=True,exist_ok=True)
    tasks,direct_labels = [],[]
    expected = {}
    for entry in manifest['games']:
        index = entry['index']
        direct_labels.extend(entry['labels'])
        for incident in entry['attempts']:
            identity = incident_key(index,incident['seat'],incident['attempt_id'],incident['committed_revisions'][0])
            if identity in expected:
                raise ValueError('Native incident inventory repeats an attempt or declaration')
            expected[identity] = incident
        handoff = json.loads((Path(directory)/'handoffs'/f'game-{index}.json').read_bytes())
        game = handoff['row']
        if (_digest(game) != handoff['sha256'] or handoff['sha256'] != entry['handoff_sha256']
                or any(game.get(k) != v for k,v in scheduled[index].items())
                or game['behavior_version'] != version or game['partition'] != 'training'
                or game['backup_auxiliary'] != by_index[index]['backup_auxiliary']):
            raise ValueError('Failure segment differs from frozen training handoff')
        tasks.append((game,handoff['sha256'],entry,Path(directory).resolve(),output,fingerprint))
    if workers == 1:
        results = map(_one_game,tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'))
        results = executor.map(_one_game,tasks)
    labels,exclusions,reasons,omissions = [],[],Counter(),[]
    try:
        for admitted,removed,missed,uncovered in results:
            labels.extend(admitted)
            exclusions.extend(removed)
            reasons.update(missed)
            omissions.extend(uncovered)
    finally:
        if executor:
            executor.shutdown()
    identities = {incident_key(d['game_index'],d['seat'],d['attempt_id'],d['committed_revision']) for d in labels}
    direct_identities = {incident_key(d['game_index'],d['seat'],d['attempt_id'],d['committed_revision'])
                         for d in direct_labels}
    direct,total = len(direct_labels),len(expected)
    if (len(identities) != len(labels) or len(direct_identities) != direct
            or direct_identities & identities or (direct_identities | identities) - expected.keys()
            or direct != causal_summary['counts'].get('verified_targets',0)
            or total != causal_summary['counts'].get('backup_incidents',0)):
        raise ValueError('Failed-attempt supervision duplicated an incident')
    absent = expected.keys() - direct_identities - identities
    omission_identities = {incident_key(d['game_index'],d['seat'],d['attempt_id'],d['committed_revisions'][0])
                           for d in omissions}
    if len(omission_identities) != len(omissions) or omission_identities != absent:
        raise ValueError('Coverage diagnostics omitted or duplicated an uncovered native incident')
    summary = dict(format=FORMAT,observed_incidents=total,direct_choice_incidents=direct,
        failed_attempt_incidents=len(labels),penalized_incidents=direct+len(labels),
        coverage=(direct+len(labels))/total if total else 1.,uncovered_incidents=total-direct-len(labels),
        sampled_choices=sum(d['samples'] for d in labels),outcome_exclusions=exclusions,
        unverified_reasons=dict(reasons),omissions=omissions,
        causal_manifest_sha256=causal_summary['manifest_sha256'])
    receipt = output/'coverage.json'
    _receipt(receipt,summary)
    summary = dict(summary,manifest_path=str(receipt),manifest_sha256=_sha(receipt))
    if absent:
        raise IncompleteBackupCoverage(summary,receipt)
    return labels,summary
