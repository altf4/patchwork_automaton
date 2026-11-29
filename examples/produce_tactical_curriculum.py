"""Generate and resume an all-family, quota-balanced tactical corpus on CPU."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import time

from patchwork_automaton.replay.tactical_challenges import _candidate, verify_challenge
from patchwork_automaton.replay.tactical_combo import FAMILIES as COMBO, certified
from patchwork_automaton.replay.tactical_combo_decks import MECHANISMS, packages
from patchwork_automaton.replay.tactical_coverage import DiversityAudit, count_role_cards, training_acceptance
from patchwork_automaton.replay.tactical_dataset import (
    CONTROL_FAMILIES, FAMILIES, PARTITIONS, VERSION, canonical, digest, file_hash, position_partition, runtime_fingerprint)
from patchwork_automaton.replay.tactical_holdout import card_holdout
from patchwork_automaton.replay.tactical_setup import SetupRejected
from patchwork_automaton.replay.tactical_standard_pool import standard_pool_provenance


# Each completed batch is an atomic restart point. Keep draws independent of
# process scheduling, wall clock, and the number of installed worker cores.
BATCH = 8
NATURAL_FAMILY = 'combo_development'


@lru_cache(maxsize=128)
def _package_pool(part, holdout_seed, known):
    holdout = card_holdout(holdout_seed)
    pool = [p for p in packages() if (int(p.key[:8], 16) % 5 == 0) == (part == 'test')
            and (not known or p.key in known)
            and all(holdout.by_name[n] in ('training', part) for n in p.names)]
    by_mechanism = {}
    for package in pool:
        by_mechanism.setdefault(package.mechanism, []).append(package)
    return tuple(by_mechanism.values())


@lru_cache(maxsize=1)
def _heldout_packages():
    return tuple(frozenset(p.names) for p in packages() if int(p.key[:8], 16) % 5 == 0)


def contains_test_package(row):
    if row['partition'] == 'test' or 'package' in row['diversity']:
        return False
    # Full combo builds already exclude undeclared package pieces in combo_groups.
    # A small tactical deck could still coincidentally include both held-out pieces.
    return any(any(core <= names for core in _heldout_packages())
               for names in map(set, row['setup']['decks']))


def check_mechanisms(runtime, config):
    """Reject seeds that reserve an indispensable engine or its only working partner."""
    if not set(COMBO) <= set(config['families']):
        return
    for part, quota in quotas(config, 'pilot').items():
        if not quota or part == 'validation':
            continue
        pools = _package_pool(part, config['holdout_card_seed'], ())
        proven = {g[0].mechanism for g in pools if any(certified(runtime, p) for p in g)}
        missing = set(MECHANISMS) - proven
        if missing:
            raise ValueError(f"Holdout seed {config['holdout_card_seed']} lacks a native {part} package for {sorted(missing)}")


def mechanism_targets(conn, config, family, stage, needed):
    # Assembly can grade selection for all five mechanisms, including those whose
    # execution prompt rarely has an immediate native lethal.
    # Very small diagnostic corpora can report partial coverage.
    if family != 'combo_assembly' or not set(COMBO) <= set(config['families']):
        return {}
    targets = {}
    for part in ('training', 'test'):
        if quotas(config, stage)[part] >= len(MECHANISMS) and needed[part]:
            # EXISTS seeks directly into the mechanism index even in a large corpus.
            missing = [m for m in sorted(MECHANISMS) if not conn.execute(
                f"""select 1 from records where pkg is not null and part=? and {_where(stage)}
                    and json_extract(record,'$.diversity.mechanism')=? limit 1""", (part, m)).fetchone()]
            if missing:
                targets[part] = missing
    return targets


def candidates(runtime, config, stage, family, cursor, needed, known, natural_only, mechanisms):
    holdout = card_holdout(config['holdout_card_seed'])
    rng = random.Random(digest(['production-v1', config['seed'], stage, family, cursor]))
    rows, rejected = [], Counter()
    for _ in range(BATCH):
        seed = rng.getrandbits(64)
        decision = rng.choice(('attackers', 'blockers')) if family == 'combat' else None
        package, part, opening = None, None, 'mixed'
        if family in COMBO:
            possible = [p for p in PARTITIONS if needed[p] and (p != 'validation' or known)]
            if not possible:
                raise ValueError(f'No training package to supply {family} validation')
            part = rng.choice(possible)
            choices = _package_pool(part, holdout.seed, known if part == 'validation' else ())
            if part in mechanisms:
                choices = [g for g in choices if g[0].mechanism in mechanisms[part]]
            if not choices:
                rejected['no compatible package'] += 1
                continue
            package = rng.choice(rng.choice(choices))
            if natural_only and part == 'validation':
                opening = 'natural'
        try:
            rows.extend(_candidate(runtime, family, seed, decision, 'coverage', needed, set(),
                                   config['solver'], holdout, package, combo_start=opening, combo_partition=part))
        except SetupRejected as error:
            rejected[str(error)] += 1
    return rows, rejected


def connect(root, config):
    conn = sqlite3.connect(root / 'progress.sqlite', timeout=90)
    conn.execute('pragma journal_mode=WAL')
    conn.executescript("""
        create table if not exists protocol(spec text primary key);
        create table if not exists state(stage text, family text, cursor integer, primary key(stage,family));
        create table if not exists records(
            id integer primary key, family text, part text, stage text, parent text unique, sig text unique,
            pkg text, natural integer, record text);
        create index if not exists cell on records(family,part,stage);
        create index if not exists combo_package on records(part,pkg) where pkg is not null;
        create index if not exists combo_mechanism on records(part,stage,json_extract(record,'$.diversity.mechanism'))
            where pkg is not null;
        create table if not exists reasons(stage text,family text,reason text,n integer,primary key(stage,family,reason));
    """)
    with conn:
        conn.execute('begin immediate')
        prior = conn.execute('select spec from protocol').fetchone()
        if prior and json.loads(prior[0]) != config:
            raise ValueError('Existing production protocol differs; use the same quotas, seeds, solver and runtime')
        if not prior:
            conn.execute('insert into protocol values(?)', (canonical(config),))
    return conn


def quotas(config, stage):
    return dict(training=config[f'{stage}_training'], validation=config['validation'], test=config['test'])


def _where(stage):
    return "stage='pilot'" if stage == 'pilot' else "stage in ('pilot','full')"


def needed_counts(conn, config, stage, family):
    target = quotas(config, stage)
    for part, count in conn.execute(f'select part,count(*) from records where family=? and {_where(stage)} group by part', (family,)):
        target[part] -= count
    if min(target.values()) < 0:
        raise ValueError(f'Production ledger exceeds {family} quotas')
    return target


def write_batch(conn, config, stage, family, cursor, rows, rejected, counts_by_role, remaining):
    with conn:
        conn.execute('begin immediate')
        # produce holds the family lock for the entire run. Avoid rescanning its
        # growing SQLite cell every eight proposals and isolate submitted worker arguments.
        remaining = dict(remaining)
        targets = mechanism_targets(conn, config, family, stage, remaining)
        for row in rows:
            part, meta = row['partition'], row['diversity']
            if remaining[part] <= 0:
                continue
            if contains_test_package(row):
                rejected['held-out combo package in a tactical deck'] += 1
                continue
            missing = targets.get(part, [])
            if remaining[part] <= len(missing) and meta.get('mechanism') not in missing:
                rejected['reserved remaining slots for unseen combo mechanisms'] += 1
                continue
            natural = row['setup']['tags'].get('opening') == 'natural'
            if family == NATURAL_FAMILY and part == 'validation' and not natural:
                done, = conn.execute("select count(*) from records where family=? and part='validation' and natural=1",
                                     (family,)).fetchone()
                if remaining[part] <= config['natural_validation'] - done:
                    continue
            if part == 'training':
                # Enforce a 10% cap per combo package across all seven families.
                if 'package' in meta:
                    count, = conn.execute("select count(*) from records where part='training' and pkg=?", (meta['package'],)).fetchone()
                    if count >= max(2, (len(COMBO) * config[f'{stage}_training'] + 9) // 10):
                        rejected['training package cap'] += 1
                        continue
                if cursor % 4 and random.Random(row['parent_id']).random() > training_acceptance(counts_by_role, meta['decision_card_roles']):
                    rejected['card prevalence sampling'] += 1
                    continue
            try:
                conn.execute('insert into records(family,part,stage,parent,sig,pkg,natural,record) values(?,?,?,?,?,?,?,?)',
                             (family, part, stage, row['parent_id'], row['position_signature'], meta.get('package'),
                              natural, canonical(row)))
            except sqlite3.IntegrityError:
                rejected['duplicate position or parent'] += 1
                continue
            remaining[part] -= 1
            if meta.get('mechanism') in missing:
                missing.remove(meta['mechanism'])
            if part == 'training':
                count_role_cards(counts_by_role, meta['decision_card_roles'])
        conn.executemany('insert into reasons values(?,?,?,?) on conflict(stage,family,reason) do update set n=n+excluded.n',
                         ((stage,family,reason,n) for reason,n in rejected.items()))
        conn.execute('insert into state values(?,?,?) on conflict(stage,family) do update set cursor=excluded.cursor',
                     (stage,family,cursor + 1))
    return remaining


def lock_families(root, families, stack):
    for family in sorted(families):
        f = stack.enter_context((root / f'{family}.lock').open('a'))
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def produce(root, runtime, config, stage, families, workers, max_proposals):
    # Disjoint family sets may run simultaneously, including in different invocations.
    # One owner reduces each family's result stream strictly by its batch index.
    with ExitStack() as locks:
        lock_families(root, families, locks)
        if (root / 'cutoff.json').exists():
            raise ValueError('Generation has been finalized at its committed cutoff')
        conn = connect(root, config)
        locks.callback(conn.close)
        active = {f: needed_counts(conn, config, stage, f) for f in families}
        active = {f:n for f,n in active.items() if any(n.values())}
        role_counts = defaultdict(lambda: defaultdict(Counter))
        # Sampling uses only training card frequencies. Publication computes the
        # full diversity report once from the global uniqueness ledger.
        for family in active:
            rows = conn.execute(f"""select json_extract(record,'$.diversity.decision_card_roles') from records
                                    where family=? and part='training' and {_where(stage)}""", (family,))
            for (roles,) in rows:
                count_role_cards(role_counts[family], json.loads(roles))
        cursors = {f:0 for f in active}
        for f,i in conn.execute('select family,cursor from state where stage=?', (stage,)):
            if f in active:
                cursors[f] = i
        allocated = cursors.copy()
        completed = {f:{} for f in active}
        pending = {}
        report_at = time.monotonic()
        with ProcessPoolExecutor(workers) as pool:
            while active:
                known = {f:tuple(sorted(r[0] for r in conn.execute(
                    "select distinct pkg from records where family=? and part='training' and pkg is not null", (f,))))
                         for f in active if f in COMBO and active[f]['validation']}
                while len(pending) < workers and active:
                    # Spread capacity evenly, then let a straggling family use all cores.
                    f = min(active, key=lambda k: (allocated[k] - cursors[k], allocated[k]))
                    i = allocated[f]
                    if i * BATCH >= max_proposals:
                        if all(allocated[k] * BATCH >= max_proposals for k in active):
                            break
                        possibles = [k for k in active if allocated[k] * BATCH < max_proposals]
                        f = min(possibles, key=lambda k: (allocated[k] - cursors[k], allocated[k]))
                        i = allocated[f]
                    done = 0
                    if f == NATURAL_FAMILY:
                        done, = conn.execute("select count(*) from records where family=? and part='validation' and natural=1", (f,)).fetchone()
                    natural = f == NATURAL_FAMILY and active[f]['validation'] <= config['natural_validation'] - done
                    mechanisms = mechanism_targets(conn, config, f, stage, active[f])
                    future = pool.submit(candidates, runtime, config, stage, f, i, active[f], known.get(f, ()), natural, mechanisms)
                    pending[future] = (f, i)
                    allocated[f] += 1
                if not pending:
                    raise ValueError(f'Proposal limit {max_proposals} reached with outstanding quotas {active}. '
                                     'Progress is saved; increase --max-proposals to continue.')
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    f, i = pending.pop(future)
                    rows = future.result()
                    if f not in active:
                        continue
                    completed[f][i] = rows
                    while cursors[f] in completed[f]:
                        i = cursors[f]
                        rows, rejected = completed[f].pop(i)
                        active[f] = write_batch(conn, config, stage, f, i, rows, rejected, role_counts[f], active[f])
                        cursors[f] += 1
                        if not any(active[f].values()):
                            print(f'{stage} {f} reached quotas after {cursors[f] * BATCH} proposals', flush=True)
                            del active[f]
                            break
                if time.monotonic() - report_at >= 30:
                    counts = dict(conn.execute(f'select part,count(*) from records where {_where(stage)} group by part'))
                    print(f'{stage} admitted {counts}; {len(active)} assigned families pending', flush=True)
                    report_at = time.monotonic()


def finalize_at_cutoff(root, config, runtime):
    """Seal every committed parent, then run the normal export and diversity audits."""
    if not (root / 'progress.sqlite').is_file():
        raise FileNotFoundError(root / 'progress.sqlite')
    with ExitStack() as locks:
        lock_families(root, config['families'], locks)
        marker = root / 'cutoff.json'
        if (root / 'full').exists() and not marker.exists():
            raise ValueError('A full corpus has already been published without a cutoff')
        conn = connect(root, config)
        locks.callback(conn.close)
        conn.execute('begin')
        counts = {(f, part): n for f, part, n in conn.execute(
            "select family,part,count(*) from records group by family,part")}
        goal = quotas(config, 'full')
        actual = {f: counts.get((f, 'training'), 0) for f in config['families']}
        expected = {(f, part): actual[f] if part == 'training' else n
                    for f in config['families'] for part, n in goal.items() if n}
        if counts != expected or any(not 0 < n <= goal['training'] for n in actual.values()):
            raise ValueError('Cutoff requires training in every family and complete original held-out quotas')
        highest, = conn.execute('select max(id) from records').fetchone()
        cutoff = dict(format='tactical-curriculum-cutoff-v1', protocol_sha256=digest(config),
                      highest_record_id=highest, training_by_family=actual,
                      validation_per_family=goal['validation'], test_per_family=goal['test'])
        conn.commit()
        if marker.exists():
            if json.loads(marker.read_text()) != cutoff:
                raise ValueError('Committed ledger differs from the sealed cutoff')
        else:
            with tempfile.TemporaryDirectory(dir=root, prefix='.cutoff-') as tmp:
                ready = Path(tmp) / 'cutoff.json'
                with ready.open('w') as f:
                    json.dump(cutoff, f, sort_keys=True, indent=2)
                    f.write('\n')
                    f.flush()
                    os.fsync(f.fileno())
                ready.rename(marker)
        print(f'Frozen {sum(actual.values()):,} training parents at row {highest:,}', flush=True)
        return publish(root, config, runtime, 'full', cutoff=cutoff)


def publish(root, config, runtime, stage, *, cutoff=None):
    """Write the existing verifiable, packable schema from the global uniqueness ledger."""
    with (root / 'publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stage == 'full' and cutoff is None and (root / 'cutoff.json').exists():
            raise ValueError('Use --finalize-at-cutoff for the frozen ledger')
        conn = connect(root, config)
        try:
            target = root / stage
            if target.is_dir():
                manifest = json.loads((target / 'manifest.json').read_text())
                if manifest['production']['protocol_sha256'] != digest(config):
                    raise ValueError('Published production manifest uses another protocol')
                if cutoff is None and 'cutoff_sha256' in manifest['production']:
                    raise ValueError('Frozen manifest requires its generation cutoff')
                if cutoff is not None and (manifest['challenge'].get('training_by_family') != cutoff['training_by_family']
                        or manifest['production'].get('cutoff_sha256') != file_hash(root / 'cutoff.json')):
                    raise ValueError('Published production manifest uses another cutoff')
                return True
            if cutoff is None and any(any(needed_counts(conn, config, stage, f).values()) for f in config['families']):
                return False
            audit, parents, axes = DiversityAudit(), Counter(), Counter()
            cells = {p:Counter() for p in PARTITIONS}
            holdout = card_holdout(config['holdout_card_seed'])
            proposals = Counter()
            for family,cursor in conn.execute(f'select family,cursor from state where {_where(stage)}'):
                proposals[family] += cursor * BATCH
            rejected = Counter()
            for family,reason,n in conn.execute(f'select family,reason,n from reasons where {_where(stage)}'):
                rejected[f'{family}/{reason}'] += n
            with tempfile.TemporaryDirectory(dir=root, prefix=f'.export-{stage}-') as tmp:
                out = Path(tmp) / 'dataset'
                out.mkdir()
                path = out / 'puzzles.jsonl'
                with path.open('w') as sink:
                    for text, in conn.execute(f'select record from records where {_where(stage)} order by family, id'):
                        row = json.loads(text)
                        part, axis = position_partition(row['diversity'], holdout)
                        if (part, axis) != (row['partition'], row['holdout_axis']):
                            raise ValueError('Stored position violates its frozen partition assignment')
                        if contains_test_package(row):
                            raise ValueError('Held-out combo package appears in another curriculum family')
                        family = row['family']
                        parents[f'{family}/{part}'] += 1
                        axes[f'{part}/{axis}'] += 1
                        for answer in row['solution']['categories']:
                            cells[part][f"{family}/{row['diversity']['shape']}/{answer}"] += 1
                        audit.add(row)
                        sink.write(text + '\n')
                count = sum(parents.values())
                natural, = conn.execute(f"""select count(*) from records where family=? and natural=1 and
                    part='validation' and {_where(stage)}""", (NATURAL_FAMILY,)).fetchone()
                if NATURAL_FAMILY in config['families'] and natural < config['natural_validation']:
                    raise ValueError('Natural combo validation quota was not reached')
                coverage = dict(independent_parents_by_family_partition=parents, proposals=proposals,
                                rejected=rejected, answer_by_structure_by_partition=cells,
                                training_answer_by_structure=cells['training'], diversity=audit.report(),
                                parents_by_holdout_axis=axes)
                if set(COMBO) <= set(config['families']):
                    for part in ('training','test'):
                        if quotas(config, stage)[part] >= len(MECHANISMS):
                            seen = coverage['diversity']['combo'][part]['mechanisms']
                            if set(seen) != set(MECHANISMS):
                                raise ValueError(f'{part} is missing native starts from {sorted(set(MECHANISMS)-set(seen))}')
                (out / 'coverage.json').write_text(json.dumps(coverage, indent=2, sort_keys=True) + '\n')
                manifest = dict(version=VERSION, runtime=config['runtime'], card_pool=standard_pool_provenance(),
                                seed=config['seed'], family='balanced', independent_parents=count, records=count,
                                solver=config['solver'], records_file='puzzles.jsonl', records_sha256=file_hash(path),
                                coverage_sha256=file_hash(out/'coverage.json'), variants=[], partition='all',
                                card_identity_holdout=holdout.receipt, challenge=dict(purpose='coverage',
                                    families=config['families'], quotas=quotas(config, stage),
                                    max_proposals_per_family=max(proposals.values())),
                                production=dict(protocol_sha256=digest(config), stage=stage,
                                    natural_validation_family=NATURAL_FAMILY,natural_validation_parents=natural))
                if cutoff is not None:
                    manifest['challenge']['training_by_family'] = cutoff['training_by_family']
                    manifest['production']['cutoff_sha256'] = file_hash(root / 'cutoff.json')
                verify_challenge(runtime, manifest, path, cutoff_path=root / 'cutoff.json')
                (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
                out.rename(target)
                print(f'Published {count} independent parents in {target}', flush=True)
            return True
        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--stage', required=True, choices=('pilot','full'))
    parser.add_argument('--finalize-at-cutoff', action='store_true',
                        help='Stop at the current committed training counts and publish with complete original holdouts')
    parser.add_argument('--workers', type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument('--families', nargs='+', choices=FAMILIES, help='Assign a disjoint subset of the declared families to this coordinator')
    family_options = parser.add_mutually_exclusive_group()
    family_options.add_argument('--corpus-families', nargs='+', choices=FAMILIES,
                                help='Families for the entire corpus. New corpora default to all current families.')
    family_options.add_argument('--control-families', action='store_const', const=CONTROL_FAMILIES, dest='corpus_families',
                                help='Generate the frozen 38-family F/G corpus.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--holdout-card-seed', type=int, default=3)
    parser.add_argument('--pilot-training', type=int, default=100)
    parser.add_argument('--full-training', type=int, default=1000)
    parser.add_argument('--validation', type=int, default=100)
    parser.add_argument('--test', type=int, default=100)
    parser.add_argument('--natural-validation', type=int, default=10,
                        help='Minimum natural starts in combo_development validation, included in its ordinary quota')
    parser.add_argument('--max-nodes', type=int, default=6000)
    parser.add_argument('--max-proposals', type=int, default=250000, help='Per stage and family; increasing this on resume preserves prior work')
    args = parser.parse_args()
    root = args.output.resolve()
    if (min(args.pilot_training, args.workers, args.max_nodes, args.max_proposals) < 1
            or args.full_training < args.pilot_training or min(args.validation, args.test, args.natural_validation) < 0
            or args.validation < args.natural_validation):
        parser.error('Invalid worker, proposal, solver, training, evaluation or natural validation limits')
    declared = args.corpus_families
    ledger = root / 'progress.sqlite'
    if declared is None and ledger.exists():
        # An installation can gain a family between an interrupted generation and its resume.
        conn = sqlite3.connect(f'{ledger.as_uri()}?mode=ro', uri=True, timeout=90)
        try:
            if conn.execute("select 1 from sqlite_master where name='protocol'").fetchone():
                prior = conn.execute('select spec from protocol').fetchone()
                if prior:
                    declared = json.loads(prior[0])['families']
        finally:
            conn.close()
    all_families = sorted(set(declared or FAMILIES))
    families = sorted(set(args.families or all_families))
    if not set(families) <= set(all_families):
        parser.error('--families must be a subset of --corpus-families')
    root.mkdir(parents=True, exist_ok=True)
    runtime = args.runtime.resolve(strict=True)
    config = dict(version=1, seed=args.seed, holdout_card_seed=args.holdout_card_seed, families=all_families,
                  pilot_training=args.pilot_training, full_training=args.full_training, validation=args.validation,
                  test=args.test, natural_validation=args.natural_validation, runtime=runtime_fingerprint(runtime),
                  solver=dict(max_nodes=args.max_nodes,horizon='return_attack'))
    if args.finalize_at_cutoff:
        if args.stage != 'full' or args.families:
            parser.error('--finalize-at-cutoff publishes the full corpus across all assigned families')
        finalize_at_cutoff(root, config, runtime)
        return
    check_mechanisms(runtime, config)
    for stage in (('pilot','full') if args.stage == 'full' else ('pilot',)):
        produce(root, runtime, config, stage, families, args.workers, args.max_proposals)
        published = publish(root, config, runtime, stage)
        if not published and stage == 'pilot' and args.stage == 'full':
            print('Assigned pilot families complete. Run --stage full after all pilot family jobs finish.', flush=True)
            return


if __name__ == '__main__':
    main()
