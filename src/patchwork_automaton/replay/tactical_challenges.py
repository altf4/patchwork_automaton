"""Quota-balanced tactical corpora and solver-certified decision reversals."""
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from ..backends.rustmage import _plain, action_options
from .tactical_coverage import DiversityAudit
from .tactical_holdout import card_holdout
from .tactical_dataset import (FAMILIES, PARTITIONS, VERSION, build_setup, canonical, describe_position,
                               digest, file_hash, flip_evidence, grade, position_partition, position_signature, runtime_fingerprint, parent_id, pin_card_pool)
from .tactical_standard_pool import standard_pool_provenance
from .tactical_combo import FAMILIES as COMBO_FAMILIES
from .tactical_combo_decks import packages
from .tactical_spell_challenges import FAMILIES as SPELL_FLIP_FAMILIES, generate_spell_challenge
from .tactical_setup import Setup, SetupRejected, apply_action, generate_combat, replay_setup
from .tactical_spells import is_strategic_action


FLIP_FAMILIES = ('combat', *SPELL_FLIP_FAMILIES, 'combo_threshold')


def _check_equipment_priority(game, root, solution):
    # Equip announcements may open a target draft before native payment fails.
    # Search can prune those at unlabeled nodes. A training label must cover
    # every strategic option the policy can actually see at its prompt.
    labels = [label for label in solution['labels'] if label['decision'] == 'priority']
    if not labels:
        return
    with game.clone() as probe:
        raw, cursor = root, 0
        for label in labels:
            for action in label['prefix'][cursor:]:
                raw = apply_action(probe, raw, action)
            cursor = len(label['prefix'])
            if raw['decision'] != 'priority' or raw['actor'] != raw['viewer'] or raw['actor'] != label['actor']:
                raise SetupRejected('equipment priority label differs from the acting-seat prompt')
            # At priority there is no combat declaration guard. The native
            # encoder keeps all finite choices and deduplicates identical ones.
            options = action_options(raw)
            if any(option.kind != 'finite' for option in options):
                raise SetupRejected('unsupported domain at equipment priority')
            actions = (option.constraints['action'] for option in options)
            strategic = {canonical(_plain(a)) for a in actions if is_strategic_action(raw, a)}
            if strategic != {canonical(a) for a in label['graded_actions']}:
                raise SetupRejected('equipment priority label does not cover the complete strategic policy menu')


def _candidate(runtime, family, seed, decision, purpose, needed, seen, solver, holdout=None, combo_package=None,
               *, combo_start='mixed', combo_partition=None):
    pair = purpose == 'flips'
    roots, rows = [], []
    for variant in (('base', 'pressure') if pair else ('base',)):
        if pair and family == 'combat':
            setup = generate_combat(runtime, seed, decision=decision, variant=variant, controlled_race=True)
        elif pair and family != 'combo_threshold':
            setup = generate_spell_challenge(runtime, seed, family, variant)
        elif combo_partition is not None:
            from .tactical_combo import generate_combo
            setup = generate_combo(runtime, seed, family, variant=variant, package=combo_package,
                                   opening=combo_start, partition_request=(combo_partition, holdout))
        else:
            setup = build_setup(runtime, seed, family, decision, variant, combo_package=combo_package)
        if pair:
            setup.tags['challenge'] = purpose
        pin_card_pool(setup, runtime)
        parent = parent_id(family, seed, decision, setup)
        with replay_setup(runtime, setup) as (game, raw):
            meta = describe_position(raw, setup)
            part, axis = position_partition(meta, holdout)
            if not needed.get(part) or (rows and part != rows[0]['partition']):
                raise SetupRejected('partition quota already met or incompatible groups')
            signature = position_signature(raw)
            if signature in seen or any(r['position_signature'] == signature for r in rows):
                raise SetupRejected('duplicate semantic position')
            solution = grade(family, game, raw, runtime=runtime, setup=setup, **solver)
            if solution['status'] != 'verified' or not solution['labels']:
                raise SetupRejected(solution.get('reason', 'no informative strategic labels'))
            if family == 'equipment':
                _check_equipment_priority(game, raw, solution)
            roots.append(raw)
            rows.append(dict(family=family, parent_id=parent, generator_seed=seed,
                             variant=variant, pair_kind='base' if variant == 'base' else 'flip',
                             partition=part, position_signature=signature, diversity=meta,
                             setup=setup.to_dict(), solution=solution))
            if holdout is not None:
                rows[-1]['holdout_axis'] = axis
    if pair:
        rows[1]['flip_proof'] = flip_evidence(*roots, *(r['solution'] for r in rows))
    return rows


def balanced_corpus(runtime, output, *, families, quotas, seed=42, purpose='coverage',
                    max_nodes=6000, horizon='return_attack', max_attempts=None, holdout_card_seed=None):
    """Generate the same count per selected family for each requested split.

    Reserve structures, card combinations and any requested card identities.
    Within training quotas, give less frequent decision sources more exposure.
    """
    families = tuple(families)
    if (not families or len(set(families)) != len(families) or not set(families) <= set(FAMILIES)
            or not quotas or set(quotas) - set(PARTITIONS)
            or any(type(n) is not int or n < 0 for n in quotas.values()) or not any(quotas.values())):
        raise ValueError('Expected distinct known families and positive total partition quotas')
    if purpose not in ('coverage', 'flips') or (purpose == 'flips' and not set(families) <= set(FLIP_FAMILIES)):
        raise ValueError(f'Choose coverage or one of the flip families {FLIP_FAMILIES}')
    if (max_nodes < 1 or horizon not in ('return_attack', 'current_combat')
            or (max_attempts is not None and max_attempts < 1)):
        raise ValueError('Invalid search or proposal budget')
    limits = {part: quotas.get(part, 0) for part in PARTITIONS}
    solver = dict(max_nodes=max_nodes, horizon=horizon)
    runtime_info = runtime_fingerprint(runtime)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    per_family_budget = max_attempts or max(600, sum(limits.values()) * (300 if purpose == 'flips' else 70))
    seen = set()
    audit = DiversityAudit()
    holdout = card_holdout(holdout_card_seed)
    holdout_axes = Counter()
    parents, proposals, rejected = Counter(), Counter(), Counter()
    cells = {part: Counter() for part in PARTITIONS}
    with TemporaryDirectory(prefix='.balanced-', dir=output.parent) as tmp:
        stage = Path(tmp)
        with (stage / 'puzzles.jsonl').open('w') as sink:
            for family in families:
                rng = random.Random(digest(['balanced-v1', seed, family, purpose]))
                needed = dict(limits)
                for _ in range(per_family_budget):
                    if not any(needed.values()):
                        break
                    native_seed = rng.getrandbits(64)
                    decision = rng.choice(('attackers', 'blockers')) if family == 'combat' else None
                    proposals[family] += 1
                    known = audit.training_combo_packages()
                    package = None
                    if (family in COMBO_FAMILIES and limits['training'] and needed['validation'] and known
                            and not needed['training'] and (not needed['test'] or proposals[family] % 2)):
                        package = rng.choice([p for p in packages() if p.key in known])
                    try:
                        rows = _candidate(runtime, family, native_seed, decision, purpose, needed, seen, solver, holdout, package)
                    except SetupRejected as error:
                        rejected[f'{family}/{error}'] += 1
                        continue
                    part = rows[0]['partition']
                    meta = rows[0]['diversity']
                    if part == 'validation' and 'package' in meta and limits['training'] and meta['package'] not in known:
                        rejected[f'{family}/validation requires a familiar package'] += 1
                        continue
                    if audit.combo_package_full(part, meta, limits['training'] * sum(f in COMBO_FAMILIES for f in families)):
                        rejected[f'{family}/training package cap'] += 1
                        continue
                    if part == 'training' and proposals[family] % 4:
                        probability = audit.training_acceptance(family, rows[0]['diversity']['decision_card_roles'])
                        if random.Random('cards-' + rows[0]['parent_id']).random() > probability:
                            rejected[f'{family}/card prevalence sampling'] += 1
                            continue
                    needed[part] -= 1
                    parents[f'{family}/{part}'] += 1
                    if holdout is not None:
                        holdout_axes[f"{part}/{rows[0]['holdout_axis']}"] += 1
                    for row in rows:
                        audit.add(row)
                        seen.add(row['position_signature'])
                        for answer in row['solution']['categories']:
                            cells[part][f"{family}/{row['diversity']['shape']}/{answer}"] += 1
                        sink.write(canonical(row) + '\n')
                if any(needed.values()):
                    raise ValueError(f'{family} unmet parent quotas {needed} after {per_family_budget} proposals: '
                                     f'{rejected.most_common(6)}')
        coverage = dict(independent_parents_by_family_partition=parents, proposals=proposals,
                        rejected=rejected, answer_by_structure_by_partition=cells,
                        training_answer_by_structure=cells['training'], diversity=audit.report())
        if holdout is not None:
            coverage['parents_by_holdout_axis'] = holdout_axes
        (stage / 'coverage.json').write_text(json.dumps(coverage, indent=2, sort_keys=True) + '\n')
        manifest = dict(version=VERSION, runtime=runtime_info, card_pool=standard_pool_provenance(), seed=seed, family='balanced',
                        independent_parents=sum(parents.values()), records=len(seen), solver=solver,
                        records_file='puzzles.jsonl', records_sha256=file_hash(stage / 'puzzles.jsonl'),
                        coverage_sha256=file_hash(stage / 'coverage.json'),
                        variants=['pressure'] if purpose == 'flips' else [], partition='all',
                        challenge=dict(purpose=purpose, families=list(families), quotas=limits,
                                       max_proposals_per_family=per_family_budget))
        if holdout is not None:
            manifest['card_identity_holdout'] = holdout.receipt
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        output.mkdir()
        for name in ('puzzles.jsonl', 'coverage.json', 'manifest.json'):
            (stage / name).replace(output / name)
    return manifest


def verify_challenge(runtime, manifest, records_path, *, cutoff_path=None):
    """Recheck quotas and pair evidence after the ordinary native verifier passes."""
    config = manifest['challenge']
    if (config['purpose'] not in ('coverage', 'flips') or not config['families']
            or len(config['families']) != len(set(config['families']))
            or not set(config['families']) <= set(FAMILIES)
            or (config['purpose'] == 'flips' and not set(config['families']) <= set(FLIP_FAMILIES))
            or set(config['quotas']) != set(PARTITIONS)
            or any(type(n) is not int or n < 0 for n in config['quotas'].values())):
        raise ValueError('Invalid challenge families, purpose, or partition quotas')
    expected = Counter({(family, part): n for family in config['families']
                        for part, n in config['quotas'].items() if n})
    production = manifest.get('production', {})
    if 'training_by_family' in config or 'cutoff_sha256' in production:
        from .tactical_cutoff import sealed_training_counts
        if cutoff_path is None:
            cutoff_path = Path(records_path).parent.parent / 'cutoff.json'
        actual, _ = sealed_training_counts(manifest, cutoff_path)
        for family, n in actual.items():
            expected[family, 'training'] = n
    counts = Counter()
    combo_keys = {part: set() for part in PARTITIONS}
    pending = None
    with Path(records_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['variant'] == 'base' and row['pair_kind'] == 'base':
                if pending is not None:
                    raise ValueError('Missing flip partner')
                counts[row['family'], row['partition']] += 1
                if row['family'] in COMBO_FAMILIES:
                    combo_keys[row['partition']].add(row['diversity']['package'])
                if config['purpose'] == 'flips':
                    pending = row
            elif (config['purpose'] == 'flips' and pending is not None and row['variant'] == 'pressure'
                  and row['pair_kind'] == 'flip' and row['parent_id'] == pending['parent_id']
                  and row['family'] == pending['family'] and row['partition'] == pending['partition']):
                with replay_setup(runtime, Setup.from_dict(pending['setup'])) as (_, a):
                    with replay_setup(runtime, Setup.from_dict(row['setup'])) as (_, b):
                        proof = flip_evidence(a, b, pending['solution'], row['solution'])
                if proof != row['flip_proof']:
                    raise ValueError('Stored flip evidence disagrees with the replay')
                pending = None
            else:
                raise ValueError('Unexpected or orphaned challenge sibling')
    if pending is not None or counts != expected:
        raise ValueError('Challenge did not fulfill its declared independent-parent quotas')
    if config['quotas']['training'] and combo_keys['validation'] - combo_keys['training']:
        raise ValueError('A validation combo build lacks a familiar training package')
    if combo_keys['test'] & (combo_keys['training'] | combo_keys['validation']):
        raise ValueError('A held-out combo package appears in another split')
