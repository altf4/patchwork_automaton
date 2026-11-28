"""Pack engine-verified tactical choices using Hartford's acting-seat policy inputs."""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import tempfile

import numpy as np

from ..backends.rustmage import _plain
from ..core import Handle
from ..neural.rustmage_observation import learning_observation
from .auto_payment import _funding
from .cache_hartford_native import atomic_json, digest
from . import decklist_features
from .combat_declarations import CombatDeclarationGuard, DECLARATIONS
from .hartford_native_features import PackedBuilder, VERSION
from .hartford_native_policy import large
from .tactical_spells import MECHANICAL_ACTIONS

FORMAT = 'rustmage-tactical-labels-v1'
DECKLIST_FORMAT = 'rustmage-tactical-labels-v2-decklist'
PARTITIONS = ('training', 'validation', 'test')


def key(action):
    return json.dumps(_plain(action), sort_keys=True, separators=(',', ':'), allow_nan=False)


def action_masks(raw, actions, label):
    """Align native actions BEFORE the encoder projects them into its vocabulary."""
    menu = [key(a) for a in actions]
    if len(menu) != len(set(menu)):
        raise ValueError('Duplicate semantic action in policy menu')
    strategic = {key(a) for a in actions if not _funding(raw, a)
                 and a['kind'] not in MECHANICAL_ACTIONS}
    if 'graded_actions' in label and {key(a) for a in label['graded_actions']} != strategic:
        raise ValueError('Solver did not grade the complete strategic policy menu')
    accepted = {key(a) for a in label['accepted_actions']}
    if not accepted or not accepted <= strategic:
        raise ValueError('Accepted action outside eligible policy menu')
    return (np.asarray([a in accepted for a in menu], bool),
            np.asarray([a in strategic for a in menu], bool))


def actor_view(raw):
    if raw.get('viewer') != raw.get('actor') or raw.get('actor') not in ('P0', 'P1'):
        raise ValueError('Expected a private observation from the acting seat')
    match = SimpleNamespace(session='tactical', handle=Handle('rustmage', 'game', 'tactical'),
                            _raw=lambda viewer: raw)
    view = learning_observation(match, raw['actor'])
    if raw['decision'] in DECLARATIONS:
        guard = CombatDeclarationGuard()
        guard.observe(raw)
        view, forced = guard.prepare(view, match)
        if forced is not None:
            return view, ()
    return view, None


def actor_menu(encoder, raw):
    view, forced = actor_view(raw)
    if forced is not None:
        return view, ()
    if any(large(option) for option in view.decision.options if option.kind != 'finite'):
        raise ValueError('Factored domain requires factor-specific tactical labels')
    return view, encoder.expand_options(view.decision)


def encode_label(encoder, raw, label):
    if label.get('actor', raw['actor']) != raw['actor'] or label.get('decision', raw['decision']) != raw['decision']:
        raise ValueError('Replayed prompt differs from the verified label')
    if raw['decision'] not in DECLARATIONS and 'graded_actions' not in label:
        raise ValueError('Noncombat labels must include the verified strategic menu')
    view, choices = actor_menu(encoder, raw)
    if not choices:
        return None
    positive, eligible = action_masks(raw, [a for _, a in choices], label)
    if positive.sum() == eligible.sum():
        return None
    encoded = encoder.encode(view, choices=choices)
    if tuple(encoded.responses) != tuple(response for response, _ in choices):
        raise ValueError('Encoder changed tactical candidate order')
    return encoded.arrays['_compact'], positive, eligible


def labeled_rows(encoder, runtime, puzzle, solver, validator, *, eligible=True):
    from .tactical_dataset import grade
    from .tactical_setup import Setup, replay_setup, apply_action
    setup = Setup.from_dict(puzzle['setup'])
    mode = getattr(encoder, 'visibility_mode', None)
    with replay_setup(runtime, setup, visibility_mode=mode) as (game, raw):
        solution = grade(puzzle['family'], game, raw, **solver, setup=setup, runtime=runtime)
        if solution.get('status') != 'verified' or key(solution) != key(puzzle['solution']):
            raise ValueError('Replayed solver result differs from recorded tactical labels')
        checked = {k:v for k,v in raw.items() if k != 'decklist_visibility'} if mode else raw
        validator.check(puzzle, setup, checked, solution)
        if not eligible:
            return
        if mode and puzzle['family'] in ('mulligan', 'bottom') and mode != 'Control':
            from .tactical_openings import solve_opening
            solution = solve_opening(game, raw, puzzle['family'], setup=setup, known_list=True)
        witness = solution['witness']
        cursor = 0
        previous = -1
        for label in solution['labels']:
            length = len(label['prefix'])
            if (length <= previous or length >= len(witness) or label['prefix'] != witness[:length]
                    or witness[length] not in label['accepted_actions']):
                raise ValueError('Label is not on the verified principal variation')
            while cursor < length:
                raw = apply_action(game, raw, witness[cursor])
                cursor += 1
            meta = dict(actor=raw['actor'], decision=raw['decision'], prefix_length=length, categories=solution['categories'])
            if 'x_domain' in label:
                from .tactical_x_policy import x_factors
                if not raw.get('x_choice') or label.get('decision') != raw['decision'] or label.get('actor') != raw['actor']:
                    raise ValueError('Factored X actor or native prompt differs')
                view, _ = actor_view(raw)
                for path, atom in x_factors(encoder, view, label).items():
                    yield atom, dict(meta, factor_path=path)
            else:
                atom = encode_label(encoder, raw, label)
                if atom is not None:
                    yield atom, meta
            previous = length


def index_parents(path):
    """Use offsets so the full corpus of native setup traces need not fit in RAM."""
    parents = defaultdict(list)
    partitions = {}
    families = set()
    with path.open('rb') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            parent, part = row['parent_id'], row['partition']
            if not isinstance(parent, str) or not parent or part not in PARTITIONS:
                raise ValueError('Invalid parent ID or partition')
            if partitions.setdefault(parent, part) != part:
                raise ValueError('One tactical parent occurs in multiple partitions')
            families.add(row['family'])
            parents[parent].append(offset)
    if not parents:
        raise ValueError('Empty tactical corpus')
    return parents, partitions, sorted(families)


def check_observable_label(seen, atom):
    """Identical actor inputs must admit a consistent strategic response."""
    record, positive, _ = atom
    hash_state = hashlib.sha256()
    values = (*record.nodes, *record.local, *record.context, record.roles, record.edges,
              record.refs, record.ref_values, record.board_nodes, record.identity_ids,
              record.identity_base_nodes, record.identity_roles, record.identity_context)
    values += (record.ability_group_ids, record.ability_unique_ids)
    if getattr(record, 'visibility_mode', None):
        values += tuple(getattr(record, name) for name in decklist_features.ARRAYS)
    for value in values:
        array = np.asarray(value)
        hash_state.update(f'{array.dtype.str}:{array.shape}:'.encode())
        hash_state.update(array.tobytes())
    signature = hash_state.digest()
    accepted = frozenset(np.flatnonzero(positive))
    shared = seen.get(signature, accepted) & accepted
    if not shared:
        raise ValueError('Identical encoded inputs have incompatible tactical labels')
    seen[signature] = shared


def save_shard(root, name, part, rows):
    builder = PackedBuilder()
    for atom, _ in rows:
        builder.append(atom[0])
    arrays = builder.finish()
    arrays['positive'] = np.concatenate([atom[1] for atom, _ in rows])
    arrays['eligible'] = np.concatenate([atom[2] for atom, _ in rows])
    arrays['sample_weight'] = np.array([m['weight'] for _, m in rows], np.float32)
    arrays['family'] = np.array([m['family_index'] for _, m in rows], np.int32)
    directory = root / name
    directory.mkdir()
    files = {}
    for field, value in arrays.items():
        file = directory / (field + '.npy')
        np.save(file, value, allow_pickle=False)
        files[file.name] = digest(file)
    return dict(path=name, partition=part, samples=len(rows), files=files,
                parents=sorted({m['parent_id'] for _, m in rows})), arrays


def score_shard(model, arrays, rows, stream, temperature):
    from .hartford_native_model import TensorStore
    store = TensorStore(arrays)
    scores = []
    factored = {}
    for start in range(0, len(rows), 64):
        ids = np.arange(start, min(len(rows), start + 64), dtype=np.int32)
        logits = model.actor(store.batch(ids), training=False).numpy().astype(np.float64)
        splits = arrays['action_splits'][start:start + len(ids) + 1]
        for i, scores_i in zip(ids, np.split(logits, splits[1:-1] - splits[0]), strict=True):
            atom, meta = rows[i]
            if not np.all(np.isfinite(scores_i)):
                raise ValueError('Nonfinite tactical actor logits')
            strategic = scores_i[atom[2]] / temperature
            strategic = np.exp(strategic - np.max(strategic))
            strategic_probability = strategic[atom[1][atom[2]]].sum() / strategic.sum()
            prob = scores_i / temperature
            prob = np.exp(prob - np.max(prob))
            prob /= np.sum(prob)
            if 'factor_path' in meta:
                group = meta['parent_id'], meta['variant'], meta['prefix_length']
                nodes, group_meta = factored.setdefault(group, ({}, dict(meta)))
                path = meta['factor_path']
                if path in nodes:
                    raise ValueError('Duplicate factored tactical prefix')
                conditional = np.zeros_like(prob)
                conditional[atom[2]] = strategic / strategic.sum()
                nodes[path] = atom[1], prob, conditional
                continue
            accepted = float(prob[atom[1]].sum())
            result = dict(meta, accepted_probability=accepted,
                          strategic_accepted_probability=float(strategic_probability),
                          greedy_accepted=bool(atom[1][np.argmax(prob)]))
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            scores.append(result)
    from .tactical_x_policy import joint_x_score
    for nodes, meta in factored.values():
        del meta['factor_path']
        meta['weight'] *= len(nodes)
        accepted, strategic, greedy = joint_x_score(nodes)
        result = dict(meta, accepted_probability=accepted, strategic_accepted_probability=strategic,
                      greedy_accepted=greedy, decoder_factors=len(nodes))
        stream.write(json.dumps(result, allow_nan=False) + '\n')
        scores.append(result)
    return scores


def score_groups(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {key: dict(independent_parents=len({row['parent_id'] for row in group}),
                      informative_prefixes=len(group),
                      accepted_probability=float(np.average([row['accepted_probability'] for row in group],
                                                            weights=[row['weight'] for row in group])))
            for key, group in sorted(groups.items())}


def summarize(scores, *, individual_card_holdout=False):
    groups = defaultdict(list)
    for row in scores:
        groups[(row['partition'], row['family'])].append(row)
    result = {}
    for (part, family), rows in groups.items():
        weights = [m['weight'] for m in rows]
        axis_scores = score_groups(rows, 'holdout_axis')
        axes = ('neither',) if part == 'training' else ('structure_only', 'card_combination_only', 'both')
        if individual_card_holdout and part != 'training':
            from .tactical_holdout import IDENTITY_AXES
            axes += IDENTITY_AXES
        for axis in axes:
            axis_scores.setdefault(axis, dict(independent_parents=0, informative_prefixes=0, accepted_probability=None))
        roots = defaultdict(dict)
        for m in rows:
            if m['prefix_length'] == 0:
                roots[m['parent_id']][m['variant']] = m
        pairs = [(variants['base'], v) for variants in roots.values() if 'base' in variants
                 for v in variants.values() if v['pair_kind'] == 'flip']
        result.setdefault(part, {})[family] = dict(
            by_structure=score_groups(rows, 'structure'), by_holdout_axis=axis_scores,
            confirmed_flip_pairs=len(pairs),
            both_roots_greedy_accepted=(float(np.mean([a['greedy_accepted'] and b['greedy_accepted']
                                                       for a, b in pairs])) if pairs else None),
            both_roots_accepted_probability=(float(np.mean([a['accepted_probability'] * b['accepted_probability']
                                                             for a, b in pairs])) if pairs else None),
            parents=len({m['parent_id'] for m in rows}), informative_prefixes=len(rows),
            **{metric: float(np.average([m[metric] for m in rows], weights=weights))
               for metric in ('accepted_probability', 'strategic_accepted_probability', 'greedy_accepted')})
    return result


def load_actor(checkpoint, expected_sha256, runtime, *, verify_encoder=False):
    from .native_playback import RustNativeEncoder, VerifiedEncoder, library_path
    from ..neural.standard_policy import StandardPolicy
    if digest(checkpoint) != expected_sha256:
        raise ValueError('Checkpoint checksum differs')
    os.environ.setdefault('PATCHWORK_NATIVE_ENCODER_LIBRARY', str(runtime / 'libpatchwork_replay_converter.so'))
    if digest(library_path()) != digest(runtime / 'libpatchwork_replay_converter.so'):
        raise ValueError('Selected native encoder differs from runtime bundle')
    saved = json.loads(checkpoint.with_suffix('.manifest.json').read_bytes())
    encoder_type = VerifiedEncoder if verify_encoder else RustNativeEncoder
    mode = saved.get('visibility_mode')
    encoder = encoder_type(saved['cards'], allow_concede=saved['allow_concede'], visibility_mode=mode)
    policy = StandardPolicy.load(checkpoint, encoder=encoder)
    if policy.model.memory_size != 0 or policy.model.input_format not in (VERSION, decklist_features.VERSION):
        raise ValueError('Tactical labels require a stateless Hartford native policy')
    return policy


def prepare(manifest_path, checkpoint, output, runtime, policy_sha, *, score_partitions=('validation',),
            temperature=.5, verify_encoder=False):
    from .tactical_dataset import VERSION as GENERATOR_VERSION, RUNTIME_FILES, RecordValidator, position_partition, runtime_fingerprint
    from .tactical_holdout import holdout_from_manifest
    if manifest_path.is_dir():
        manifest_path = manifest_path / 'manifest.json'
    if not np.isfinite(temperature) or temperature <= 0 or set(score_partitions) - set(PARTITIONS):
        raise ValueError('Invalid scoring temperature or partitions')
    manifest = json.loads(manifest_path.read_bytes())
    holdout = holdout_from_manifest(manifest)
    if manifest['version'] != GENERATOR_VERSION or digest(manifest_path.parent / 'coverage.json') != manifest['coverage_sha256']:
        raise ValueError('Unsupported generator version or coverage checksum mismatch')
    source = (manifest_path.parent / manifest['records_file']).resolve(strict=True)
    if not source.is_relative_to(manifest_path.parent.resolve()) or digest(source) != manifest['records_sha256']:
        raise ValueError('Tactical source checksum or location differs')
    runtime = Path(runtime).resolve(strict=True)
    hashes = runtime_fingerprint(runtime)
    policy = load_actor(checkpoint, policy_sha, runtime, verify_encoder=verify_encoder)
    encoder = policy.encoder
    if hashes != manifest['runtime']:
        pin = json.loads((runtime / 'runtime-pin.json').read_text())
        parent_files = pin.get('control_runtime_files', {})
        control = dict(revision=pin['revision'], schema=pin['schema'],
                       **{k:parent_files.get(name) for k,name in RUNTIME_FILES.items()})
        if (not encoder.visibility_mode or pin.get('decklist_visibility') != decklist_features.SCHEMA
                or control != manifest['runtime']):
            raise ValueError('Tactical runtime fingerprint differs from generated corpus')
    fingerprint = encoder.manifest()['fingerprint']
    parents, partitions, families = index_parents(source)
    mode = getattr(encoder, 'visibility_mode', None)
    cohort = hashlib.sha256()
    coverage = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    with tempfile.TemporaryDirectory(prefix='.tactical-', dir=output.parent) as tmp:
        root = Path(tmp) / 'output'
        root.mkdir()
        scores, shards, observable = [], [], {}
        pending = {p: [] for p in PARTITIONS}
        indifferent = Counter()
        validator = RecordValidator(holdout)
        with source.open('rb') as puzzles, (root / 'scores.jsonl').open('w') as stream:
            def flush(part):
                rows = pending[part]
                if not rows:
                    return
                shard, arrays = save_shard(root, f'{part}-{len(shards):05d}', part, rows)
                shards.append(shard)
                if part in score_partitions:
                    scores.extend(score_shard(policy.model, arrays, rows, stream, temperature))
                rows.clear()

            for parent, offsets in parents.items():
                group = []
                part = partitions[parent]
                parent_axis = None
                for offset in offsets:
                    puzzles.seek(offset)
                    puzzle = json.loads(puzzles.readline())
                    if puzzle['variant'] == 'base':
                        meta = puzzle['diversity']
                        _, parent_axis = position_partition(meta, holdout)
                    if parent_axis is None:
                        raise ValueError('Expected a base parent with a valid partition reservation')
                    eligible = True
                    if mode:
                        # Every arm must support both true registrations even if its
                        # own inputs would hide an out-of-vocabulary card.
                        eligible = all(encoder.deck_identity_id(n) for deck in puzzle['setup']['decks'] for n in deck)
                        if eligible:
                            coverage['eligible'] += 1
                            cohort.update(key([parent,puzzle['variant']]).encode() + b'\n')
                        else:
                            coverage['excluded_starting_identity_outside_catalogue'] += 1
                    for atom, metadata in labeled_rows(encoder, runtime, puzzle, manifest['solver'], validator,
                                                       eligible=eligible):
                        check_observable_label(observable, atom)
                        group.append((atom, dict(metadata, parent_id=parent, partition=part, holdout_axis=parent_axis,
                            family=puzzle['family'], family_index=families.index(puzzle['family']),
                            structure=puzzle['diversity']['shape'],
                            variant=puzzle['variant'], pair_kind=puzzle['pair_kind'])))
                if not group:
                    indifferent[part] += 1
                    continue
                choices = Counter((m['variant'], m['prefix_length']) for _, m in group)
                for _, metadata in group:
                    metadata['weight'] = 1 / (len(choices) * choices[metadata['variant'], metadata['prefix_length']])
                pending[part].extend(group)
                if len(pending[part]) >= 512:
                    flush(part)
            for part in PARTITIONS:
                flush(part)
        validator.check_size(manifest)
        if 'challenge' in manifest:
            from .tactical_challenges import verify_challenge
            verify_challenge(runtime, manifest, source)
        result = dict(format=DECKLIST_FORMAT if mode else FORMAT, representation=policy.model.input_format, encoder_fingerprint=fingerprint,
                      checkpoint_sha256=policy_sha, source_manifest_sha256=digest(manifest_path),
                      runtime=hashes, families=families, shards=shards, parents_without_labels=indifferent,
                      distinct_encoded_decisions=len(observable),
                      score_temperature=temperature, scored_partitions=list(score_partitions),
                      score_scope='Parent-weighted verified witness decisions, summing complete accepted decoder paths for X',
                      scores=summarize(scores, individual_card_holdout=holdout is not None))
        if mode:
            result.update(visibility_mode=mode, game_coverage=dict(coverage),
                          common_cohort_sha256=cohort.hexdigest())
        if holdout is not None:
            result['card_identity_holdout'] = holdout.receipt
        atomic_json(root / 'dataset.json', result)
        root.rename(output)
    return result


def training_shards(path, fingerprint):
    """Validate only the training partition for use by the replay trainer."""
    from .train_hartford_native import arrays_at
    data = json.loads(path.read_bytes())
    if ((data.get('format'), data.get('representation')) not in
            ((FORMAT, VERSION), (DECKLIST_FORMAT, decklist_features.VERSION))
            or data.get('encoder_fingerprint') != fingerprint):
        raise ValueError('Tactical and replay representations differ')
    shards = []
    owners = {}
    for shard in data['shards']:
        part = shard['partition']
        if part not in PARTITIONS or not shard['parents']:
            raise ValueError('Invalid tactical shard provenance')
        for parent in shard['parents']:
            if owners.setdefault(parent, part) != part:
                raise ValueError('Tactical dataset leaks a parent across splits')
        if part != 'training':
            continue
        directory = (path.parent / shard['path']).resolve()
        if not directory.is_relative_to(path.parent.resolve()):
            raise ValueError('Tactical shard outside dataset')
        actual = {f.name for f in directory.glob('*.npy')}
        if not actual or actual != set(shard['files']):
            raise ValueError('Tactical shard file list changed')
        for name, sha in shard['files'].items():
            if digest(directory / name) != sha:
                raise ValueError('Tactical shard checksum differs')
        arrays = arrays_at(directory, allow_all_positive=True)
        splits, pos, eligible = (arrays[k] for k in ('action_splits', 'positive', 'eligible'))
        if (len(splits) != shard['samples'] + 1 or pos.dtype != bool or eligible.dtype != bool
                or eligible.shape != pos.shape or np.any(pos & ~eligible)
                or len(pos) != splits[-1] or np.any(np.diff(splits) <= 0)
                or np.any(np.add.reduceat(pos.astype(np.int32), splits[:-1]) == 0)
                or not np.all(np.isfinite(arrays['sample_weight']))):
            raise ValueError('Invalid tactical strategic mask, sample count or weights')
        shards.append((directory, shard['samples']))
    if not shards:
        raise ValueError('No informative training parents in tactical dataset')
    return shards
