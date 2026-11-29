"""Fixed-budget behavior cloning and validation for the procedural Magic curriculum."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .cache_hartford_native import atomic_json, digest
from .tactical_cutoff import cutoff_training_counts
from .tactical_learning import score_shard, training_shards
from .train_hartford_native import arrays_at


def read_rows(path, shard):
    directory = path.parent / shard['path']
    source = directory / 'row-metadata.jsonl'
    if not source.is_file() or digest(source) != shard.get('row_metadata_sha256'):
        raise ValueError(f'Repack tactical data with hashed row metadata: {directory}')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if (len(rows) != shard['samples'] or {row['parent_id'] for row in rows} != set(shard['parents'])
            or any(row['partition'] != shard['partition'] for row in rows)):
        raise ValueError('Tactical row provenance differs from the shard manifest')
    for row in rows:
        if 'factor_path' in row:
            row['factor_path'] = tuple(row['factor_path'])
    return rows


def _family_batches(metadata, *, seed, passes, parent_cap, batch_size):
    """Shuffle from individual shards, interleaving routines and limiting each parent's exposure."""
    rng = np.random.default_rng(seed)
    seen = Counter()
    for pass_index in range(passes):
        queues = defaultdict(deque)
        for shard in rng.permutation(len(metadata)):
            families = defaultdict(list)
            for row_index in rng.permutation(len(metadata[shard])):
                row = metadata[shard][row_index]
                if seen[row['parent_id']] < parent_cap:
                    families[row['family']].append(int(row_index))
                    seen[row['parent_id']] += 1
            for family, ids in families.items():
                for start in range(0, len(ids), batch_size):
                    queues[family].append((int(shard), ids[start:start+batch_size]))
        # Interleave families across updates, even when the producer wrote
        # one family's positions contiguously. One native shard funds a batch.
        while queues:
            for family in rng.permutation(sorted(queues)):
                items = queues[family]
                yield pass_index, items.popleft()
                if not items:
                    del queues[family]


def planned_batches(metadata, *, seed, updates, passes, parent_cap, batch_size):
    """Within each pass, sample each row at most once; cap total presentations per parent."""
    batches = _family_batches(metadata, seed=seed, passes=passes, parent_cap=parent_cap, batch_size=batch_size)
    schedule = [batch for _, batch in itertools.islice(batches, updates)]
    selected = Counter(metadata[s][i]['parent_id'] for s, ids in schedule for i in ids)
    return schedule, selected


def fixed_dose_batches(metadata, minimum, *, seed, passes, parent_cap, batch_size):
    """Cover all available parents in the first pass, then reach the registered presentation budget."""
    schedule = []
    count = 0
    for pass_index, (shard, ids) in _family_batches(metadata, seed=seed, passes=passes,
                                                    parent_cap=parent_cap, batch_size=batch_size):
        if pass_index:
            if count >= minimum:
                break
            ids = ids[:minimum-count]
        schedule.append((shard, ids))
        count += len(ids)
    if count < minimum:
        raise ValueError(f'Tactical presentation target {minimum} exceeds {count} eligible presentations')
    return schedule


def replay_batches(shards, seed, batch_size):
    rng = np.random.default_rng(seed)
    for shard in rng.permutation(len(shards)):
        count = shards[shard][1]
        ids = rng.permutation(count).astype(np.int32)
        for start in range(0, count, batch_size):
            yield int(shard), ids[start:start+batch_size]


def audit_replay_schedule(schedule, shards):
    h = hashlib.sha256()
    for shard, ids in schedule:
        h.update(shards[shard][0].name.encode() + b'\0')
        h.update(np.asarray([shard, len(ids)], dtype='<i8').tobytes())
        h.update(np.asarray(ids, dtype='<i4').tobytes())
    return h.hexdigest()


def validation_schedule(shards, seed, batch_size, sample_limit):
    result = []
    for index, ids in replay_batches(shards, seed, batch_size):
        take = min(sample_limit, len(ids))
        result.append((index, ids[:take]))
        sample_limit -= take
        if not sample_limit:
            break
    return result


def tactics_report(model, validation, families, stream):
    metrics = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    parents = defaultdict(set)
    threshold_roots = defaultdict(lambda: [0, 0.])
    for path, metadata in validation:
        arrays = arrays_at(path, allow_all_positive=True)
        splits = arrays['action_splits']
        rows = []
        for i, row in enumerate(metadata):
            segment = slice(splits[i], splits[i + 1])
            if (int(arrays['family'][i]) != row['family_index'] or row['family'] != families[row['family_index']]
                    or not np.isclose(row['weight'], arrays['sample_weight'][i])):
                raise ValueError('Packed validation row differs from its encoded family or weight')
            rows.append(((None, arrays['positive'][segment], arrays['eligible'][segment]), dict(row)))
        for scored in score_shard(model, arrays, rows, stream, .5):
            key = scored['family']
            w = scored['weight']
            metrics[key] += (w, w * scored['accepted_probability'], w * scored['greedy_accepted'])
            parents[key].add(scored['parent_id'])
            if key == 'combo_threshold' and scored['prefix_length'] == 0:
                for tag in ('lethal', 'short_of_lethal'):
                    if tag in scored['categories']:
                        bucket = threshold_roots[tag]
                        bucket[0] += 1
                        bucket[1] += scored['strategic_accepted_probability']
    if set(metrics) != set(families):
        raise ValueError('Every registered tactical family needs informative validation parents')
    by_family = {}
    for key, (weight, probability, greedy) in metrics.items():
        if not math.isclose(weight, len(parents[key]), rel_tol=1e-5):
            raise ValueError('Validation rows must give each independent parent one vote')
        by_family[key] = dict(parents=len(parents[key]), accepted_probability=probability/weight,
                              greedy_accepted=greedy/weight)
    def family_mean(names):
        return float(np.mean([by_family[k]['accepted_probability'] for k in names])) if names else None
    return dict(family_macro=family_mean(families), general_macro=family_mean([k for k in families if not k.startswith('combo_')]),
                combo_macro=family_mean([k for k in families if k.startswith('combo_')]), by_family=by_family,
                threshold_root_diagnostics={tag: dict(roots=n, strategic_error_probability=1.-probability/n)
                                            for tag, (n, probability) in threshold_roots.items()})


def select_candidate(baseline, candidates, tolerance):
    viable = [c for c in candidates if c['tactical']['family_macro'] > baseline['tactical']['family_macro']
              and c['replay']['cross_entropy'] <= baseline['replay']['cross_entropy'] + tolerance]
    return max(viable, key=lambda c: (c['tactical']['family_macro'], -c['replay']['cross_entropy'], -c['update']),
               default=None)


class BoundedStage:
    def __init__(self, args, admission):
        replay, _, partitions = admission
        packed = json.loads(args.tactical.read_text())
        self.families = packed['families']
        protocol = getattr(args, 'protocol', 'matched')
        self.fixed_dose = protocol in ('fixed-dose', 'control', 'etb-removal')
        cutoff = getattr(args, 'cutoff_source', None)
        if cutoff is not None and not self.fixed_dose:
            raise ValueError('A generation cutoff requires fixed-dose training')
        if self.fixed_dose and min(args.min_tactical_presentations, args.parents_per_routine) <= 0:
            raise ValueError('Fixed-dose training needs positive budgets')
        if protocol == 'control':
            from .control_pretraining import admit_pack
            admit_pack(args.tactical, packed, replay)
        elif protocol == 'etb-removal':
            from .etb_pretraining import admit_pack
            admit_pack(args.tactical, packed, replay)
        elif self.fixed_dose and packed.get('checkpoint_sha256') != args.parent_sha256:
            raise ValueError('Fixed-dose training needs data packed for the starting policy')
        if protocol != 'etb-removal' and getattr(args, 'require_all_families', True):
            from .tactical_dataset import CONTROL_FAMILIES, FAMILIES
            registered = {frozenset(CONTROL_FAMILIES)}
            if protocol != 'control':
                registered.add(frozenset(FAMILIES))
            if frozenset(self.families) not in registered:
                raise ValueError('The production tactical stage requires a complete registered curriculum')
        if (not self.families or len(self.families) != len(set(self.families))
                or (not self.fixed_dose and not 1 <= args.updates <= 1000) or not 1 <= args.max_tactical_passes <= 2
                or min(args.max_parent_presentations, args.batch_size, args.tactical_batch_size,
                       args.replay_validation_samples, args.checkpoints) < 1
                or args.reserve_gib < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
                or not math.isfinite(args.replay_ce_tolerance) or args.replay_ce_tolerance < 0):
            raise ValueError('Invalid supervised-stage budget or families')
        self.train = training_shards(args.tactical, replay['encoder']['fingerprint'])
        valid = training_shards(args.tactical, replay['encoder']['fingerprint'], partition='validation')
        groups = {}
        for part in ('training', 'validation'):
            shards = [s for s in packed['shards'] if s['partition'] == part]
            if self.fixed_dose and part == 'training':
                # Only these two metadata fields are used by the scheduler. Avoid retaining
                # the complete native solution and card metadata for a million decision rows.
                groups[part] = [[{'family': r['family'], 'parent_id': r['parent_id']}
                                 for r in read_rows(args.tactical, s)] for s in shards]
            else:
                groups[part] = [read_rows(args.tactical, s) for s in shards]
            if set().union(*({r['family'] for r in rows} for rows in groups[part])) != set(self.families):
                raise ValueError(f'Missing tactical families in {part}')
        self.valid = list(zip((p for p, _ in valid), groups['validation'], strict=True))
        options = dict(seed=args.seed, passes=args.max_tactical_passes, parent_cap=args.max_parent_presentations,
                       batch_size=args.tactical_batch_size)
        replay_training = partitions['training']
        if self.fixed_dose:
            self.tactical_batches = fixed_dose_batches(groups['training'], args.min_tactical_presentations, **options)
            batches_per_pass = sum(math.ceil(count / args.batch_size) for _, count in replay_training)
            replay_passes = math.ceil(len(self.tactical_batches) / batches_per_pass)
            replay_schedule = itertools.chain.from_iterable(replay_batches(replay_training, args.seed+i, args.batch_size)
                                                            for i in range(replay_passes))
        else:
            self.tactical_batches, _ = planned_batches(groups['training'], updates=args.updates, **options)
            replay_schedule = replay_batches(replay_training, args.seed, args.batch_size)
        self.replay_batches = list(itertools.islice(replay_schedule, len(self.tactical_batches)))
        self.tactical_batches = self.tactical_batches[:len(self.replay_batches)]
        n = len(self.replay_batches)
        if not n:
            raise ValueError('No matched training updates available')
        exposures = Counter(groups['training'][s][i]['parent_id'] for s, ids in self.tactical_batches for i in ids)
        repetitions = Counter((s, i) for s, indices in self.tactical_batches for i in indices)
        by_family = defaultdict(Counter)
        for shard, indices in self.tactical_batches:
            for i in indices:
                row = groups['training'][shard][i]
                by_family[row['family']][row['parent_id']] += 1
        if set(by_family) != set(self.families):
            raise ValueError('The actual supervised update schedule does not include every tactical family')
        self.validation_batches = validation_schedule(partitions['validation'], args.seed+1, args.batch_size,
                                                     args.replay_validation_samples)
        self.checks = sorted({math.ceil(n*k/min(n,args.checkpoints)) for k in range(1, min(n,args.checkpoints)+1)})
        self.protocol = dict(format='hartford-bounded-tactical-v1', seed=args.seed, device=args.device,
            replay_sha256=digest(args.replay), tactical_sha256=digest(args.tactical), parent_sha256=args.parent_sha256,
            parent_manifest_sha256=digest(args.parent.with_suffix('.manifest.json')),
            replay_batch_size=args.batch_size, tactical_batch_size=args.tactical_batch_size, learning_rate=args.learning_rate,
            max_passes=args.max_tactical_passes, max_parent_presentations=args.max_parent_presentations,
            requested_updates=args.updates, updates=n, checkpoints=self.checks, max_replay_passes=1,
            replay_loss_fraction=.8, tactical_loss_fraction=.2, tactical_scoring_temperature=.5,
            replay_validation_samples=sum(len(i) for _, i in self.validation_batches), replay_ce_tolerance=args.replay_ce_tolerance,
            family_sampling='one minibatch per remaining family per shuffled cycle, without replacement within a pass',
            actual_training_by_family={f: dict(distinct_parents=len(counts), presentations=sum(counts.values()),
                                               max_parent_presentations=max(counts.values()))
                                       for f, counts in sorted(by_family.items())},
            distinct_training_parents=len(exposures), max_observed_parent_presentations=max(exposures.values()),
            distinct_tactical_rows=len(repetitions), max_observed_row_presentations=max(repetitions.values()),
            tactical_presentations=sum(exposures.values()), tactical_schedule_sha256=hashlib.sha256(
                    json.dumps(self.tactical_batches, separators=(',', ':')).encode()).hexdigest(),
            replay_schedule_sha256=audit_replay_schedule(self.replay_batches, partitions['training']),
            replay_validation_schedule_sha256=audit_replay_schedule(self.validation_batches, partitions['validation']))

        if self.fixed_dose:
            expected = dict.fromkeys(self.families, args.parents_per_routine)
            if cutoff is not None:
                expected, cutoff_sha = cutoff_training_counts(cutoff, self.families, args.parents_per_routine,
                                                             source_sha256=packed['source_manifest_sha256'])
                self.protocol.update(registered_parents_by_family=expected, cutoff_sha256=cutoff_sha)
            if ({f:len(counts) for f,counts in by_family.items()} != expected
                    or len(exposures) != sum(expected.values())):
                raise ValueError('Fixed-dose schedule does not train on the requested independent parents per routine')
            self.protocol.update(format='fixed-dose-tactical-v1', requested_updates=None,
                                 min_tactical_presentations=args.min_tactical_presentations,
                                 parents_per_routine=args.parents_per_routine,
                                 replay_presentations=sum(len(ids) for _, ids in self.replay_batches),
                                 max_replay_passes=replay_passes, checkpoint_selection='final_update',
                                 training_arms=['mixed'])
        if protocol == 'etb-removal':
            from .etb_pretraining import RELEASE
            if n != RELEASE['updates']:
                raise ValueError('ETB removal update count differs from the registered full pass')
            self.protocol.update(format='etb-removal-pretraining-v1', source_manifest_sha256=RELEASE['source_manifest_sha256'])
        if protocol == 'control':
            from .control_pretraining import ARCHIVE_SHA256, PRESENTATIONS, UPDATES
            if n != UPDATES or self.protocol['tactical_presentations'] != PRESENTATIONS:
                raise ValueError('The Control update schedule differs from the registered training dose')
            self.protocol.update(format='control-pretraining-v1', archive_receipt_sha256=ARCHIVE_SHA256,
                                 packing_checkpoint_sha256=packed['checkpoint_sha256'])

    def fit_arm(self, model, optimizer, partitions, step, mixed_step, evaluate, save, root, actor_initial, critic_initial):
        from ..neural.inference_processes import weights_digest
        from ..neural.standard_policy import StandardPolicy
        from .hartford_native_model import TensorStore

        @lru_cache(maxsize=1)
        def data(path, tactical=False):
            return TensorStore(arrays_at(path, allow_all_positive=tactical)).data

        @lru_cache(maxsize=2)
        def aux_data(shard):
            return TensorStore(arrays_at(self.train[shard][0], allow_all_positive=True)).data

        def measure(update):
            totals = np.zeros(4, dtype=np.float64)
            for shard, ids in self.validation_batches:
                loss, hits, weights, _ = (v.numpy() for v in evaluate(data(partitions['validation'][shard][0]), ids))
                totals += [len(ids), weights.sum(), np.dot(loss, weights), np.dot(hits, weights)]
            path = root / f'validation-{update:04d}.jsonl'
            with path.with_suffix('.partial').open('w') as stream:
                tactical = tactics_report(model, self.valid, self.families, stream)
            path.with_suffix('.partial').replace(path)
            return dict(update=update, replay=dict(samples=int(totals[0]), cross_entropy=totals[2]/totals[1],
                                                   top1=totals[3]/totals[1]), tactical=tactical)
        journal = root/'bounded-state.json'
        if journal.exists():
            state = json.loads(journal.read_text())
            update = state['last_update']
            name = f'update-{update:04d}'
            model_path, opt_path = root/(name+'.keras'), root/(name+'-optimizer.npz')
            if digest(model_path) != state['history'][-1]['model_sha256'] or digest(opt_path) != state['optimizer_sha256']:
                raise ValueError('Retained checkpoint or optimizer differs from bounded resume receipt')
            restored = StandardPolicy.load(model_path)
            model.set_weights(restored.model.get_weights())
            with np.load(opt_path, allow_pickle=False) as saved:
                for i,v in enumerate(optimizer.variables):
                    v.assign(saved[str(i)])
            baseline, history = state['baseline'], state['history']
        else:
            update, history, baseline = 0, [], measure(0)
        for index in range(update, len(self.replay_batches)):
            shard, ids = self.replay_batches[index]
            arrays = data(partitions['training'][shard][0])
            if mixed_step is None:
                outcome = step(arrays, ids)
            else:
                aux_shard, aux_ids = self.tactical_batches[index]
                outcome = mixed_step(arrays, ids, aux_data(aux_shard), np.array(aux_ids, np.int32))
            if not np.isfinite(float(outcome[0])):
                raise ValueError('Nonfinite supervised update')
            update = index+1
            if update == 1 or update % 25 == 0 or update in self.checks:
                atomic_json(root/'progress.json', dict(arm=root.name, update=update, target=len(self.replay_batches),
                            loss=float(outcome[0]), auxiliary_loss=float(outcome[3])))
            if update not in self.checks:
                continue
            if int(optimizer.iterations) != update or weights_digest(model.critic.get_weights()) != critic_initial:
                raise ValueError('Bounded update budget or frozen critic differs')
            name = f'update-{update:04d}'
            save(name)
            measured = measure(update)
            measured.update(model=name+'.keras', model_sha256=digest(root/(name+'.keras')),
                            manifest_sha256=digest(root/(name+'.manifest.json')),
                            actor_sha256=weights_digest(model.actor.get_weights()))
            history.append(measured)
            opt_path = root/(name+'-optimizer.npz')
            tmp = root/'optimizer.partial.npz'
            np.savez(tmp, **{str(i):v.numpy() for i,v in enumerate(optimizer.variables)})
            tmp.replace(opt_path)
            atomic_json(journal, dict(last_update=update, baseline=baseline, history=history, optimizer_sha256=digest(opt_path)))
            print(json.dumps(dict(arm=root.name, update=update, replay=measured['replay'],
                                  tactical_family_macro=measured['tactical']['family_macro'])), flush=True)
        if all(c['actor_sha256'] == actor_initial for c in history):
            raise ValueError('No retained checkpoint changed the actor')
        atomic_json(root/'result.json', dict(updates=update, baseline=baseline, history=history,
                    actor_initial=actor_initial, critic_sha256=critic_initial, critic_unchanged=True))
        data.cache_clear()
        aux_data.cache_clear()


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'supervised.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another process is already training this supervised stage') from error
        if getattr(args, 'protocol', None) == 'standard':
            from .etb_pretraining import run_standard
            return run_standard(args)
        return _run(args)


def freeze_protocol(root, protocol):
    path = root/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Cannot resume a different supervised-stage protocol')
    atomic_json(path, protocol)


def publish_selected(root, source, policy_sha, manifest_sha, *, pretraining=None):
    final = root/'selected'
    if not final.exists():
        with TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp)/'selected'
            out.mkdir()
            shutil.copyfile(source, out/'policy.keras')
            shutil.copyfile(source.with_suffix('.manifest.json'), out/'policy.manifest.json')
            if pretraining is not None:
                atomic_json(out/'policy.pretraining.json', pretraining)
            if digest(out/'policy.keras') != policy_sha or digest(out/'policy.manifest.json') != manifest_sha:
                raise ValueError('Checkpoint or manifest changed during publication')
            out.rename(final)
    if digest(final/'policy.keras') != policy_sha or digest(final/'policy.manifest.json') != manifest_sha:
        raise ValueError('Published checkpoint differs from selected weights')
    if pretraining is not None and json.loads((final/'policy.pretraining.json').read_bytes()) != pretraining:
        raise ValueError('Published pre-training receipt differs from the selected weights')
    return 'selected/policy.keras'


def _run(args):
    from .train_hartford_native import checked_dataset, fit
    from types import SimpleNamespace
    parent_sha = digest(args.parent)
    standard = getattr(args, 'protocol', 'matched') == 'control'
    if standard and args.parent_sha256 is None:
        args.parent_sha256 = parent_sha
    if parent_sha != args.parent_sha256:
        raise ValueError('Starting policy checksum differs')
    if standard:
        from . import control_pretraining as control
        from .precomputed_curriculum import restore_curriculum
        manifest_sha = digest(args.parent.with_suffix('.manifest.json'))
        prior = control.prior_pretraining(args.parent, parent_sha, manifest_sha)
        if prior is not None:
            freeze_protocol(args.output, dict(format='control-pretraining-v1', updates=0,
                            parent_sha256=parent_sha, parent_manifest_sha256=manifest_sha,
                            archive_receipt_sha256=control.ARCHIVE_SHA256, pretraining_status='already_pretrained'))
            checkpoint = publish_selected(args.output, args.parent, parent_sha, manifest_sha, pretraining=prior)
            selection = dict(status='selected', pretraining_status='already_pretrained', checkpoint=checkpoint,
                             parent_sha256=parent_sha, winner=dict(update=0, model_sha256=parent_sha, manifest_sha256=manifest_sha))
            atomic_json(args.output/'selection.json', selection)
            return selection
        if digest(args.replay) != control.REPLAY_SHA256:
            raise ValueError('Ordinary replay differs from the registered Control replay dataset')
        corpus = restore_curriculum(args.curriculum, args.curriculum_cache)
        args.tactical = corpus/'packed/dataset.json'
        args.cutoff_source = corpus/'data/full/manifest.json'
    admission = checked_dataset(args.replay)
    stage = BoundedStage(args, admission)
    root = args.output
    freeze_protocol(root, stage.protocol)
    results = {}
    for arm in (('mixed',) if stage.fixed_dose else ('replay-only', 'mixed')):
        where = root/arm
        fit(SimpleNamespace(dataset=args.replay, output=where, seed=args.seed, epochs=1, patience=1,
            learning_rate=args.learning_rate, device=args.device, batch_size=args.batch_size, smoke=False,
            reserve_gib=args.reserve_gib, parent=args.parent, parent_sha256=args.parent_sha256,
            tactical_dataset=args.tactical if arm=='mixed' else None, tactical_weight=.2),
            admission=admission, stage=stage)
        result = json.loads((where/'result.json').read_text())
        if ([h['update'] for h in result['history']] != stage.checks or result['updates'] != stage.protocol['updates']
                or not result['critic_unchanged']):
            raise ValueError('Arm checkpoint history does not match the fixed budget')
        for item in result['history']:
            cp = where/item['model']
            if digest(cp) != item['model_sha256'] or digest(cp.with_suffix('.manifest.json')) != item['manifest_sha256']:
                raise ValueError('Retained checkpoint differs from the supervised receipt')
        results[arm] = result
    mixed = results['mixed']
    parent = mixed['baseline']
    if stage.fixed_dose:
        winner = mixed['history'][-1]
        selection = dict(status='selected', parent_sha256=args.parent_sha256, baseline=parent, winner=winner,
            rule='fixed final update after all registered training parents and the minimum tactical presentation budget',
            tactical_gain_over_parent=winner['tactical']['family_macro']-parent['tactical']['family_macro'],
            replay_ce_delta=winner['replay']['cross_entropy']-parent['replay']['cross_entropy'])
    else:
        control = results['replay-only']
        if control['actor_initial'] != mixed['actor_initial'] or control['critic_sha256'] != mixed['critic_sha256']:
            raise ValueError('Supervised arms started from different parent weights')
        winner = select_candidate(parent, mixed['history'], args.replay_ce_tolerance)
        selection = dict(status='blocked' if winner is None else 'selected',
            rule='highest mixed validation family macro above imitation within the replay cross-entropy tolerance; ties use replay CE, then earlier update',
            parent_sha256=args.parent_sha256, baseline=parent, replay_ce_tolerance=args.replay_ce_tolerance,
            best_eligible_control=select_candidate(parent, control['history'], args.replay_ce_tolerance))
        if winner is None:
            selection['reason'] = 'No retained mixed checkpoint improved held-out tactical macro within the replay tolerance'
        else:
            match = next(c for c in control['history'] if c['update'] == winner['update'])
            selection.update(winner=winner, matched_control=match,
                tactical_gain_over_imitation=winner['tactical']['family_macro']-parent['tactical']['family_macro'],
                tactical_gain_over_control=winner['tactical']['family_macro']-match['tactical']['family_macro'])
    if winner is not None:
        pretraining = None
        if standard:
            pretraining = control.completion_receipt(winner['model_sha256'], winner['manifest_sha256'], parent_sha)
            selection['pretraining_status'] = 'trained'
        selection['checkpoint'] = publish_selected(root, root/'mixed'/winner['model'], winner['model_sha256'],
                                                   winner['manifest_sha256'], pretraining=pretraining)
    atomic_json(root/'selection.json', selection)
    return selection
