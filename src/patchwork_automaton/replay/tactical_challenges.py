"""Quota-balanced tactical corpora and solver-certified decision reversals."""
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .tactical_coverage import DiversityAudit
from .tactical_dataset import (FAMILIES, PARTITIONS, VERSION, build_setup, canonical, describe_position,
                               digest, file_hash, flip_evidence, grade, partition_for, position_signature, runtime_fingerprint)
from .tactical_spell_challenges import FAMILIES as SPELL_FLIP_FAMILIES, generate_spell_challenge
from .tactical_setup import Setup, SetupRejected, generate_combat, replay_setup


FLIP_FAMILIES = ('combat', *SPELL_FLIP_FAMILIES)


def _candidate(runtime, family, seed, decision, purpose, needed, seen, solver):
    pair = purpose == 'flips'
    parent = digest([VERSION, family, seed, decision])
    roots, rows = [], []
    for variant in (('base', 'pressure') if pair else ('base',)):
        if pair and family == 'combat':
            setup = generate_combat(runtime, seed, decision=decision, variant=variant, controlled_race=True)
        elif pair:
            setup = generate_spell_challenge(runtime, seed, family, variant)
        else:
            setup = build_setup(runtime, seed, family, decision, variant)
        with replay_setup(runtime, setup) as (game, raw):
            meta = describe_position(raw, setup)
            part = partition_for(meta['structure_group'], meta['card_group'])
            if not needed.get(part) or (rows and part != rows[0]['partition']):
                raise SetupRejected('partition quota already met or incompatible groups')
            signature = position_signature(raw)
            if signature in seen or any(r['position_signature'] == signature for r in rows):
                raise SetupRejected('duplicate semantic position')
            solution = grade(family, game, raw, runtime=runtime, setup=setup, **solver)
            if solution['status'] != 'verified' or not solution['labels']:
                raise SetupRejected(solution.get('reason', 'no informative strategic labels'))
            roots.append(raw)
            rows.append(dict(family=family, parent_id=parent, generator_seed=seed,
                             variant=variant, pair_kind='base' if variant == 'base' else 'flip',
                             partition=part, position_signature=signature, diversity=meta,
                             setup=setup.to_dict(), solution=solution))
    if pair:
        rows[1]['flip_proof'] = flip_evidence(*roots, *(r['solution'] for r in rows))
    return rows


def balanced_corpus(runtime, output, *, families, quotas, seed=42, purpose='coverage',
                    max_nodes=6000, horizon='return_attack', max_attempts=None):
    """Generate the same count per selected family for each requested split.

    Assignment uses the existing frozen structural/card holdout rule. Candidate
    admission uses only feasibility, native labels and the preset cell quotas.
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
                    try:
                        rows = _candidate(runtime, family, native_seed, decision, purpose, needed, seen, solver)
                    except SetupRejected as error:
                        rejected[f'{family}/{error}'] += 1
                        continue
                    part = rows[0]['partition']
                    needed[part] -= 1
                    parents[f'{family}/{part}'] += 1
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
        (stage / 'coverage.json').write_text(json.dumps(coverage, indent=2, sort_keys=True) + '\n')
        manifest = dict(version=VERSION, runtime=runtime_info, seed=seed, family='balanced',
                        independent_parents=sum(parents.values()), records=len(seen), solver=solver,
                        records_file='puzzles.jsonl', records_sha256=file_hash(stage / 'puzzles.jsonl'),
                        coverage_sha256=file_hash(stage / 'coverage.json'),
                        variants=['pressure'] if purpose == 'flips' else [], partition='all',
                        challenge=dict(purpose=purpose, families=list(families), quotas=limits,
                                       max_proposals_per_family=per_family_budget))
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        output.mkdir()
        for name in ('puzzles.jsonl', 'coverage.json', 'manifest.json'):
            (stage / name).replace(output / name)
    return manifest


def verify_challenge(runtime, manifest, records_path):
    """Recheck quotas and pair evidence after the ordinary native verifier passes."""
    config = manifest['challenge']
    if (config['purpose'] not in ('coverage', 'flips') or not config['families']
            or len(config['families']) != len(set(config['families']))
            or not set(config['families']) <= set(FAMILIES)
            or (config['purpose'] == 'flips' and not set(config['families']) <= set(FLIP_FAMILIES))
            or set(config['quotas']) != set(PARTITIONS)
            or any(type(n) is not int or n < 0 for n in config['quotas'].values())):
        raise ValueError('Invalid challenge families, purpose, or partition quotas')
    counts = Counter()
    pending = None
    with Path(records_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['variant'] == 'base' and row['pair_kind'] == 'base':
                if pending is not None:
                    raise ValueError('Missing flip partner')
                counts[row['family'], row['partition']] += 1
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
    expected = Counter({(family, part): n for family in config['families']
                        for part, n in config['quotas'].items() if n})
    if pending is not None or counts != expected:
        raise ValueError('Challenge did not fulfill its declared independent-parent quotas')
