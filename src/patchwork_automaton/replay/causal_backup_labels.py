"""Bounded self-play negatives, derived from immutable training handoffs.

Outcome trajectories are never input to the auxiliary loss. A verified upstream
choice is recovered from the exact original, per-seat behavior sample, including
when the game has no outcome. The caller applies outcome_exclusions to PPO.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle

import numpy as np

from .backup_failure_records import STAGED_FAMILIES, _receipt, attributable_option, explicit_reset
from .block_failure_records import _persist
from .hartford_native_features import PackedBuilder, VERSION
from .runtime_227 import FAILURES, RUNTIME_REVISION, RUNTIME_SCHEMA
from ..neural.rollout_records import read_trajectory
from ..rl.hartford_evaluation import sha256


LEGACY_FORMAT = 'hartford-counterfactual-backup-v1'
FORMAT = 'hartford-proven-backup-v2'
ROUND_FORMAT = 'hartford-proof-only-backup-round-v2'
RESET = 'ResetCostSelection'



def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_legacy_counterfactual(meta):
    """Validate the upstream label without asserting that a partial reset undid a mana tap."""
    proof = meta['proof']
    original, alternative = proof['original_outcome'], proof['counterfactual_outcome']
    source = meta['source']
    seat, attempt, revision = meta['seat'], meta['evidence']['attempt_id'], meta['revision']
    if (meta['format'] != LEGACY_FORMAT or meta['partition'] != 'training' or seat not in (0, 1)
            or meta['family'] not in STAGED_FAMILIES or type(attempt) is not int
            or proof['status'] != 'verified' or proof['schema'] != RUNTIME_SCHEMA
            or proof['runtime_revision'] != RUNTIME_REVISION or meta['actor'] != f'P{seat}'
            or meta['actor'] != proof['actor'] or proof['attempt_id'] != attempt
            or not 0 <= revision == meta['causal_revision'] == proof['revision']
            <= proof['before_revision'] == meta['before_revision'] < meta['committed_revision']
            or meta['turn'] != proof['turn'] or meta['decision'] != proof['decision']
            or meta['action'] != proof['selected_action'] or meta['options'] != proof['options']
            or meta['action'] == proof['alternative_action']
            or proof['alternative_action'] not in meta['options']
            or not attributable_option(meta['options'], meta['chosen_index'])
            or original['player'] != meta['actor'] or alternative['player'] != meta['actor']
            or original['attempt_id'] != attempt or alternative['attempt_id'] != attempt
            or original['outcome'] not in ('failed', 'recovering') or original.get('reason') not in FAILURES
            or alternative['outcome'] != 'completed'
            or any(original.get(k) != alternative.get(k) for k in ('source','ability','turn'))
            or type(source['raw_sample_index']) is not int or source['raw_sample_index'] < 0
            or any(len(bytes.fromhex(source[k])) != 32 for k in (
                'raw_sha256','decisions_sha256','receipt_sha256','handoff_sha256','game_manifest_sha256'))):
        raise ValueError('Upstream policy label disagrees with signed behavior or native counterfactual')


def _ordered_subset(menu, native):
    """Guards can remove options. Their order and identity must stay intact."""
    it = iter(native)
    return all(any(a == item for a in it) for item in menu)


def _row_classes(arrays,name):
    """Weighted embedding bags are invariant to input order and duplicate columns."""
    splits, columns, vals = (arrays[f'{name}_{s}'] for s in ('splits','indices','values'))
    classes = {}
    rows = []
    for start,end in zip(splits[:-1],splits[1:]):
        weights = Counter()
        for col,val in zip(columns[start:end],vals[start:end],strict=True):
            weights[int(col)] += float(val)
        key = tuple(sorted((c,v) for c,v in weights.items() if v))
        rows.append(classes.setdefault(key,len(classes)))
    return [rows[i] for i in arrays[name+'_row_ids']]


def actor_aliases(arrays, target):
    """Other choices with the same action-dependent inputs to the Hartford v6 actor.

    Object IDs alone cannot separate two identical permanents. The base encoder
    adds one round of typed outgoing-edge messages, and the identity residual
    combines that updated node with its card embedding. Provenance-only ability
    IDs and game-wide inputs don't participate in comparisons of siblings.
    """
    bases = _row_classes(arrays,'nodes')
    local = _row_classes(arrays,'local')
    messages = [[] for _ in bases]
    for src,dest,kind in np.asarray(arrays['edges']).reshape(-1,3):
        messages[src].append((bases[src],bases[dest],int(kind)))
    nodes = [(base,tuple(sorted(edges))) for base,edges in zip(bases,messages,strict=True)]
    identities = [(int(card),nodes[n]) if i else () for i,(card,n) in enumerate(
        zip(arrays['identity_ids'],arrays['identity_base_nodes'],strict=True))]
    refs = [Counter() for _ in local]
    for (choice,ref),value in zip(np.asarray(arrays['refs']).reshape(-1,2),arrays['ref_values'],strict=True):
        # References address real nodes starting at 0. TensorStore shifts them
        # past the dummy node before gather; role and edge indices already do.
        n = int(ref) + 1
        refs[choice][('base',bases[n])] += float(value)
        for edge in messages[n]:
            refs[choice][('message',edge)] += float(value)
    keys = [(local[i],tuple(nodes[n] for n in role),tuple(identities[n] for n in ids),
             tuple(sorted((k,v) for k,v in refs[i].items() if v)))
            for i,(role,ids) in enumerate(zip(arrays['roles'],arrays['identity_roles'],strict=True))]
    return [i for i,key in enumerate(keys) if i!=target and key==keys[target]]


def validate_counterfactual(meta):
    from .payment_failure_proof import validate_payment_proof
    from .combat_backup_proof import validate_combat_proof

    proof, source = meta['proof'], meta['source']
    seat, attempt, revision = meta['seat'], meta['evidence']['attempt_id'], meta['revision']
    index, menu = meta['chosen_index'], meta['options']
    if (meta['format'] != FORMAT or meta['partition'] != 'training' or type(seat) is not int or seat not in (0,1)
            or proof['status'] != 'verified' or proof['schema'] != RUNTIME_SCHEMA
            or proof['runtime_revision'] != RUNTIME_REVISION or meta['actor'] != f'P{seat}'
            or proof['actor'] != meta['actor'] or proof['attempt_id'] != attempt
            or ('committed_revision' in proof and proof['committed_revision'] != meta['committed_revision'])
            or not 0 <= revision == meta['causal_revision'] == proof['revision']
            <= proof['before_revision'] == meta['before_revision'] < meta['committed_revision']
            or meta['turn'] != proof['turn'] or meta['decision'] != proof['decision']
            or type(index) is not int or not 0 <= index < len(menu)
            or menu[index] != meta['action'] or meta['action'] != proof['selected_action']
            or meta['action'] == proof['alternative_action'] or proof['alternative_action'] not in menu
            or not _ordered_subset(menu, proof['options']) or not attributable_option(menu, index)
            or meta['cause'] != proof['proof_kind'] or meta['attribution'] != 'verified_choice'
            or source['menu_sha256'] != _digest(menu)
            or type(source['raw_sample_index']) is not int or source['raw_sample_index'] < 0
            or any(len(bytes.fromhex(source[k])) != 32 for k in (
                'raw_sha256','decisions_sha256','receipt_sha256','handoff_sha256','game_manifest_sha256',
                'learner_checkpoint_sha256'))):
        raise ValueError('Training label disagrees with original behavior or native proof')
    if meta['family'] in STAGED_FAMILIES and type(attempt) is int:
        validate_payment_proof(proof)
    elif meta['family'] in ('attack','block') and attempt is None:
        if meta['source_cause'] != proof['cause'] or meta['recovery_action'] != proof['recovery_action']:
            raise ValueError('Combat proof differs from its backup')
        validate_combat_proof(proof)
    else:
        raise ValueError('Unsupported native backup proof family')


def _audit(game, seat, directory):
    player = f'P{seat}'
    location = (game.get('rollback_audit_by_seat') or {}).get(player)
    natural = (game.get('rollback_training_by_seat') or {}).get(player)
    if not location:
        if natural:
            raise ValueError('Committed trajectory lacks a raw audit directory')
        return None
    audit = Path(location).resolve()
    if (audit.parent != directory / 'trajectories'
            or not audit.name.startswith(f"game-{game['index']:06d}-p{seat}.audit-")):
        raise ValueError(f'Unexpected raw audit path {audit}')
    trace = audit / 'decisions.jsonl'
    raw = [p for p in (audit/'raw.pkl.gz', audit/'raw.rlt') if p.is_file()]
    if not trace.exists() or not raw:
        if natural:
            raise ValueError('Committed trajectory audit is missing')
        return None
    if trace.is_symlink() or len(raw) != 1 or raw[0].is_symlink():
        raise ValueError('Ambiguous raw behavior stream')
    paths = dict(raw_path=str(raw[0]), decisions_path=str(trace))
    if natural and any(natural[k] != v for k,v in {**paths, 'seat':player}.items()):
        raise ValueError('Raw behavior audit differs from sealed pruning receipt')
    return paths


def _read_decisions(audit, first_events, interrupted):
    # The archive may contain thousands of repetitions including private menus.
    # Keep only compact steps up to the first source event of each attempt.
    # Verification itself has a stricter native replay budget.
    by_rev = defaultdict(list)
    for event in first_events:
        by_rev[event['before_revision']].append(event)
    last = max(by_rev)
    rows = []
    next_sample = 0
    with Path(audit['decisions_path']).open('rb') as stream:
        for line in stream:
            if interrupted and not line.endswith(b'\n'):
                break
            row = json.loads(line)
            revision = row['revision']
            if rows and rows[-1]['next_revision'] != revision:
                raise ValueError('Behavior decision trace is discontinuous')
            start, stop = row['raw_sample_range']
            if next_sample != start or stop < start or row['next_revision'] <= revision:
                raise ValueError('Inconsistent per-seat sample offsets')
            next_sample = stop
            events = row.pop('events')
            for event in by_rev.get(revision, ()):
                if not (row['actor'] == f"P{event['seat']}" and row['action'] == event['recovery_action']
                        and row['next_revision'] == event['committed_revision'] and event['evidence'] in events):
                    raise ValueError('Committed native rollback differs from original engine audit')
            rows.append(row)
            if revision >= last:
                break
    return rows


def _original_samples(audit, indices, interrupted):
    """Read each potentially large trusted seat pickle at most once, stopping at the last target."""
    result = {}
    if indices:
        try:
            for index, sample in enumerate(read_trajectory(audit['raw_path'])):
                if index in indices:
                    result[index] = sample
                    if len(result) == len(indices):
                        break
        except (EOFError, pickle.UnpicklingError):
            if not interrupted:
                raise
        if not interrupted and len(result) != len(indices):
            raise ValueError('Missing upstream behavior sample in sealed trajectory')
    return result


def _behavior_menu(proof, event, step, sample):
    # Raw PPO stores the original compact tensors. The tracker additionally
    # records the ordered, guarded action IDs in each event's native prefix.
    # A partial reset can exclude the decision from that prefix. For those old
    # traces, the payment/priority guard only removes options. Equal native and
    # sampled arities then imply that none were removed (factored menus excluded).
    ev = event['evidence']
    snapshots = [s for s in [ev.get('attempt_origin'), *ev.get('prefix', [])]
                 if s and s['revision'] == step['revision']]
    options = proof['options']
    menu = options
    recorded = None
    for snap in snapshots:
        if (snap['actor'] != step['actor'] or snap['decision'] != step['decision']
                or snap['forced'] or snap.get('factors')
                or snap['requested'] != proof['selected_action'] or snap['action'] != step['action']):
            return None
        if snap.get('options') is not None:
            menu = snap['options']
            if not _ordered_subset(menu, options) or (recorded is not None and menu != recorded):
                return None
            recorded = menu
    if not snapshots and event['family'] in ('attack','block'):
        return None
    index = int(sample.action)
    mask = np.asarray(sample.arrays['candidate_mask'])
    if (len(menu) < 2 or not 0 <= index < len(menu) or menu[index] != proof['selected_action']
            or proof['alternative_action'] not in menu or mask.shape != (len(menu),)
            or not np.all(mask) or np.shape(sample.log_probs) != (len(menu),)
            or len(sample.arrays['_compact'].roles) != len(menu)):
        return None
    return menu


def _write_target(game, entry, event, proof, step, sample, audit, fingerprint, out, handoff_hash, certify):
    from .block_cancel_loss import _read_event
    index = int(sample.action)
    menu = _behavior_menu(proof,event,step,sample)
    record = sample.arrays['_compact']
    if menu is None or record.input_format != VERSION:
        return None, 'original_menu_or_sample_mismatch'
    revision, seat = step['revision'], event['seat']
    source = dict(raw_path=audit['raw_path'], raw_sha256=audit['raw_sha256'],
                  decisions_path=audit['decisions_path'], decisions_sha256=audit['decisions_sha256'],
                  raw_sample_index=step['raw_sample_range'][0], receipt_sha256=entry['receipt_sha256'],
                  game_manifest_sha256=game['backup_auxiliary']['sha256'], handoff_sha256=handoff_hash,
                  learner_checkpoint_sha256=game['learner_checkpoint_sha256'],
                  behavior_version=game['behavior_version'], menu_sha256=_digest(menu))
    file = out / f"game-{game['index']}-p{seat}-rev-{revision}.npz"
    meta = dict(format=FORMAT, seed=game['seed'], game_index=game['index'], seat=seat, actor=step['actor'],
                partition='training', revision=revision, causal_revision=revision, decision=step['decision'],
                turn=proof['turn'], feature_version=VERSION, encoder_fingerprint=fingerprint,
                before_revision=event['before_revision'], committed_revision=event['committed_revision'],
                family=event['family'], cause=proof['proof_kind'], evidence=dict(attempt_id=proof['attempt_id']),
                source_cause=event['cause'], recovery_action=event['recovery_action'], attribution='verified_choice',
                proof=proof, source=source, options=menu, chosen_index=index, action=menu[index], label_file=file.name)
    validate_counterfactual(meta)
    packed = PackedBuilder()
    packed.append(record, action=index)
    arrays = packed.finish()
    aliases = actor_aliases(arrays,index)
    if menu.index(proof['alternative_action']) in aliases:
        return None, 'actor_cannot_distinguish_verified_alternative'
    certificates = certify(proof,menu,aliases) if aliases else []
    if certificates is None:
        return None, 'uncertified_actor_alias'
    meta['alias_certificates'] = certificates
    arrays['event_metadata'] = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))
    _persist(file, arrays)
    _receipt(file.with_suffix('.json'), meta)
    _read_event(file, fingerprint)
    return dict(path=str(file), sha256=sha256(file), seed=game['seed'], game_index=game['index'],
                seat=seat, causal_revision=revision, committed_revision=event['committed_revision'],
                family=event['family'], attempt_id=proof['attempt_id'], behavior_version=game['behavior_version'],
                partition='training', learner_checkpoint_sha256=game['learner_checkpoint_sha256'],
                receipt_sha256=sha256(file.with_suffix('.json')), game_manifest_sha256=source['game_manifest_sha256']), None


def _resolve_seat(game, seat, groups, directory, fingerprint, out, handoff_hash):
    from .payment_failure_proof import verify_payments
    from .combat_backup_proof import verify_combat

    audits = []
    writes = []
    exclusions = []
    reasons = Counter()
    audit = _audit(game, seat, directory)
    candidates = [(key, pair) for key,group in groups.items() for pair in group['witnesses'].values()]
    interrupted = game.get('reason') == 'wall_clock_timeout'
    timeline = _read_decisions(audit,[event for _,(_,event) in candidates],interrupted) if audit and candidates else []
    steps = {row['revision']:row for row in timeline}
    witnesses = defaultdict(list)
    for key, (_,event) in candidates:
        if event['before_revision'] in steps:
            witnesses[key[0]].append(event)
        elif audit and not interrupted:
            raise ValueError('Missing committed backup in complete native trace')
    proofs = {}
    for kind,verify in [('payment', verify_payments),('combat', verify_combat)]:
        if witnesses[kind]:
            for (p, identity), proof in verify(game,timeline,witnesses[kind]).items():
                if p != seat or (kind,identity) not in groups:
                    raise ValueError('Unexpected native proof identity')
                proofs[kind,identity] = proof
    joins = []
    for key,group in groups.items():
        kind, identity = key
        proof = proofs.get(key) or {}
        entry = dict(seat=seat, family=group['family'], attempt_id=group['attempt_id'],
                     committed_revisions=group['commits'], observed_resets=group['resets'], status='abstained')
        audits.append(entry)
        if proof.get('status') != 'verified':
            reason = proof.get('reason') or ('unsupported_backup_witness' if not group['witnesses'] else
                'missing_behavior_audit' if not audit else 'incomplete_or_unverified_witness')
            entry['reason'] = reason
            reasons[reason] += 1
            continue
        if proof['attempt_id'] != group['attempt_id'] or proof['actor'] != f'P{seat}':
            raise ValueError('Native proof belongs to another attempt or actor')
        sources = [pair for pair in group['witnesses'].values() if
                   pair[1]['before_revision'] == proof['before_revision']]
        if len(sources) != 1:
            raise ValueError('Native proof has no unique original rollback receipt')
        step = steps.get(proof['revision'])
        if step is None or step['actor'] != proof['actor'] or step['decision'] != proof['decision']:
            raise ValueError('Native proof has no matching original decision')
        substituted = proof['proof_kind'] == 'rejected_combat_finish'
        executed = {'kind':'CancelAttackDeclaration'} if substituted else proof['selected_action']
        if (step['forced'] or step['requested'] != proof['selected_action'] or step['action'] != executed
                or step['raw_sample_range'][1] != step['raw_sample_range'][0]+1):
            entry['reason'] = 'no_unique_original_policy_choice'
            reasons[entry['reason']] += 1
            continue
        joins.append((proof['revision'],entry,sources[0],proof,step))
    if joins:
        audit.update(raw_sha256=sha256(audit['raw_path']), decisions_sha256=sha256(audit['decisions_path']))
        natural = (game.get('rollback_training_by_seat') or {}).get(f'P{seat}')
        if natural and any(natural[k] != audit[k] for k in ('raw_sha256','decisions_sha256')):
            raise ValueError('Raw behavior audit differs from sealed pruning receipt')
    samples = _original_samples(audit,{step['raw_sample_range'][0] for *_,step in joins},interrupted)
    alias_checks = 0

    def certify(proof,menu,indices):
        from .alias_backup_proof import certify_aliases
        nonlocal alias_checks
        if alias_checks >= 4:
            return None
        alias_checks += 1
        return certify_aliases(game,timeline,proof,menu,indices)

    seen = set()
    for revision, entry, (raw_entry,event), proof, step in sorted(joins,key=lambda j:(j[0],j[2][1]['before_revision'])):
        i = step['raw_sample_range'][0]
        if revision in seen:
            reason = 'decision_already_penalized'
        elif i not in samples:
            reason = 'incomplete_behavior_sample'
        else:
            label, reason = _write_target(game,raw_entry,event,proof,step,samples[i],audit,fingerprint,out,handoff_hash,certify)
            if label:
                seen.add(revision)
                writes.append(label)
                exclusions.append(dict(game_index=game['index'],seat=seat,revision=revision,raw_sample_index=i))
                entry.update(status='verified', reason=proof['proof_kind'], target_revision=revision,
                             source_revision=event['before_revision'])
                continue
        entry['reason'] = reason
        reasons[reason] += 1
    return writes, exclusions, audits, reasons


def _one_game(args):
    index, scheduled, pointer, original, directory, out, fingerprint = args
    h = json.loads((directory/'handoffs'/f'game-{index}.json').read_bytes())
    game, signed = h['row'], h['sha256']
    if (_digest(game) != signed or any(game.get(k) != v for k,v in scheduled.items())
            or game['backup_auxiliary'] != pointer or game['partition'] != 'training'):
        raise ValueError('Causal labels require the exact verified training handoff')
    path = Path(pointer['path'])
    if sha256(path) != pointer['sha256']:
        raise ValueError('Backup manifest changed after raw admission')
    manifest = json.loads(path.read_bytes())
    labels = {(d['seat'],d['committed_revision'],d['family']):d for d in original}
    if len(labels) != len(original):
        raise ValueError('Duplicate raw training labels')
    counts, reasons = Counter(), Counter()
    by_seat = defaultdict(dict)
    for entry in sorted(manifest['events'], key=lambda e:(e['committed_revision'],e['seat'],e['family'])):
        seat = entry['seat']
        desc = labels.pop((seat,entry['committed_revision'],entry['family']), None)
        if (bool(desc) != bool(entry['label_file']) or seat not in scheduled['backup_seats']
                or (desc and (desc['partition'] != 'training' or desc['receipt_sha256'] != entry['receipt_sha256']
                       or desc['sha256'] != entry['label_sha256'] or desc['game_index'] != index
                       or desc['learner_checkpoint_sha256'] != scheduled['learner_checkpoint_sha256']
                       or desc['behavior_version'] != game['behavior_version']))):
            raise ValueError('Invalid or missing provisional label')
        source = (path.parent/entry['receipt']).resolve()
        if not source.is_relative_to(path.parent) or sha256(source) != entry['receipt_sha256']:
            raise ValueError('Native source receipt missing or changed')
        event = json.loads(source.read_bytes())
        if any(event[k] != entry[k] for k in ('seat','family','cause','committed_revision','causal_revision','label_file')):
            raise ValueError('Native source receipt and game manifest disagree')
        attempt, family = event['evidence'].get('attempt_id'), event['family']
        is_reset = entry['cause'] == RESET
        if is_reset and not explicit_reset(event):
            raise ValueError('Missing committed payment reset witness')
        payment = family in STAGED_FAMILIES and type(attempt) is int
        combat = family in ('attack','block') and attempt is None
        kind = 'payment' if payment else 'combat' if combat else 'unsupported'
        # A native attempt keeps one identity through every reset even when
        # its family has no specialized choice-level proof implementation.
        key = (kind,attempt if type(attempt) is int else entry['committed_revision'])
        group = by_seat[seat].setdefault(key,dict(family=family,attempt_id=attempt,commits=[],resets=0,witnesses={}))
        if group['family'] != family:
            raise ValueError('Conflicting families for native attempt')
        group['commits'].append(entry['committed_revision'])
        counts['observed_backups'] += 1
        if is_reset:
            group['resets'] += 1
            counts['observed_resets'] += 1
        outcome = event['evidence'].get('native_outcome') or {}
        if payment and is_reset:
            group['witnesses'].setdefault('first_reset',(entry,event))
        elif payment and outcome.get('outcome') == 'failed' and outcome.get('attempt_id') == attempt:
            group['witnesses'].setdefault('failed_attempt',(entry,event))
        elif combat and event['cause'] in ('forced_dead_end','rejected_finish'):
            group['witnesses']['declaration'] = (entry,event)
    if labels:
        raise ValueError('Unreferenced raw backup labels')
    accepted, exclusions, attempts = [], [], []
    for seat,groups in sorted(by_seat.items()):
        targets, cuts, decisions, skipped = _resolve_seat(game,seat,groups,directory,fingerprint,out,signed)
        accepted.extend(targets)
        exclusions.extend(cuts)
        attempts.extend(decisions)
        reasons.update(skipped)
    counts['backup_incidents'] = len(attempts)
    counts['verified_targets'] = len(accepted)
    counts['abstained_incidents'] = sum(reasons.values())
    if counts['backup_incidents'] != counts['verified_targets'] + counts['abstained_incidents']:
        raise ValueError('Incomplete proof accounting for backed-up incidents')
    accepted.sort(key=lambda d:(d['seat'],d['causal_revision'],d['committed_revision']))
    proof_kinds = Counter(a['reason'] for a in attempts if a['status'] == 'verified')
    return dict(index=index,handoff_sha256=signed,game_manifest_sha256=pointer['sha256'],
                original_labels=len(original), labels=accepted, counts=dict(counts), by_proof_kind=dict(proof_kinds),
                unverified_reasons=dict(reasons), attempts=attempts, outcome_exclusions=exclusions)


def causal_round_backups(rows, schedule, version, fingerprint, *, directory, output_directory,
                         verified_labels, workers=8):
    """Remap already authenticated verified_round_backups descriptors, in a CPU-only worker."""
    directory, out = Path(directory).resolve(), Path(output_directory).resolve()
    if workers < 1:
        raise ValueError('Positive number of causal verification workers required')
    if out == directory or (out.is_relative_to(directory) and out.name != 'causal-backups'):
        raise ValueError('Use a dedicated derived causal-backups directory')
    out.mkdir(parents=True, exist_ok=True)
    games = {g['index']:g for g in schedule}
    original = defaultdict(list)
    for label in verified_labels:
        original[label['game_index']].append(label)
    jobs = []
    for row in sorted(rows, key=lambda r:r['index']):
        index = row['index']
        game = games.pop(index)
        labels = original.pop(index, [])
        if row['seed'] != game['seed'] or row['behavior_version'] != version:
            raise ValueError('Wrong behavior cohort for causal supervision')
        if game['partition'] != 'training' or not game.get('backup_seats'):
            if labels or row.get('backup_auxiliary'):
                raise ValueError('Held-out games and frozen seats have no backup training targets')
            continue
        pointer = row['backup_auxiliary']
        if pointer['labels'] != len(labels):
            raise ValueError('Incomplete raw label list')
        if pointer['events']:
            jobs.append((index,game,pointer,labels,directory,out,fingerprint))
    if original or games:
        raise ValueError('Missing or duplicate games in current round')
    if len(jobs) > 1 and workers > 1:
        # Spawn avoids inheriting parent runtime threads or an initialized Rust engine.
        with ProcessPoolExecutor(max_workers=min(len(jobs),workers),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(_one_game,jobs))
    else:
        results = [_one_game(job) for job in jobs]
    accepted, exclusions = [], []
    counts, reasons, kinds = Counter(), Counter(), Counter()
    for game in results:
        kinds.update(game['by_proof_kind'])
        accepted.extend(game['labels'])
        exclusions.extend(game['outcome_exclusions'])
        reasons.update(game['unverified_reasons'])
        counts.update(game['counts'])
    summary = dict(format=ROUND_FORMAT, behavior_version=version, fingerprint=fingerprint,
                   max_labels_per_incident=1, by_proof_kind=dict(sorted(kinds.items())), raw_labels=len(verified_labels), training_labels=len(accepted),
                   counts=dict(sorted(counts.items())), unverified_reasons=dict(sorted(reasons.items())),
                   outcome_exclusions=exclusions, raw_descriptors_sha256=_digest(verified_labels),
                   schedule_sha256=_digest(schedule), label_descriptors_sha256=_digest(accepted))
    manifest = out/'manifest.json'
    _receipt(manifest, dict(summary=summary,games=results))
    return accepted, dict(summary,manifest_path=str(manifest),manifest_sha256=sha256(manifest))
