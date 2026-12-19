"""Reconcile Standard identities with engine evidence; never certify rules fidelity.

Inputs are pinned snapshots. Output deliberately distinguishes claims, explicit
gaps, and an unverified remainder. A missing gap marker is not a passing test.
"""
import collections
import hashlib
import json
import lzma
from pathlib import Path
import re
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent
BOT = HERE.parents[1]
PHASE = Path('/tmp/phase-evaluation-20261108')
ARCANA = Path('/tmp/arcana-evaluation-20261108')
RUSTMAGE = BOT / '.local/direct-standard/rustmage-e732a4bb4277'
INPUTS = {
    'standard': Path('/tmp/standard-atomic-20261108.json.xz'),
    'phase_report': Path('/tmp/phase-coverage-20261108.json'),
    'phase_metadata': Path('/tmp/phase-data-meta.json'),
    'phase_ledger': PHASE / 'crates/phase-ast/data/confirmed-misparses.toml',
    'rustmage_traits': BOT / 'src/patchwork_automaton/data/rustmage-card-traits.json',
    'arcana_registry': ARCANA / 'arcana-cards/src/register_all.rs',
}

def revision(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()

standard = json.loads(lzma.decompress(INPUTS['standard'].read_bytes()))
phase = json.loads(INPUTS['phase_report'].read_text())
phase_meta = json.loads(INPUTS['phase_metadata'].read_text())
rustmage = json.loads(INPUTS['rustmage_traits'].read_text())
misparses = {x['key']: x for x in tomllib.loads(INPUTS['phase_ledger'].read_text())['face']}

# Cosmetic reversible-card variants share an Oracle ID. Count each deckable
# identity once; a meld result is required with each parent, not another card.
identities = {}
meld_results = []
for name, faces in standard['data'].items():
    front = faces[0]
    assert front['legalities']['standard'] == 'Legal'
    if front['layout'] == 'meld' and front.get('side') == 'b':
        meld_results.append(name)
        continue
    oid = front['identifiers']['scryfallOracleId']
    if oid not in identities or len(name) < len(identities[oid][0]):
        identities[oid] = (name, faces)

phase_by_name = collections.defaultdict(list)
for card in phase['cards']:
    phase_by_name[card['card_name'].casefold()].append(card)
rustmage_by_id = {c['provenance'].get('oracle_id'): c for c in rustmage['cards']
                  if c['provenance']['category'] == 'physical'}

arcana_by_name = {}
registry_calls = re.findall(r'crate::(\w+)::(\w+)::register\(reg\)', INPUTS['arcana_registry'].read_text())
disclosure = re.compile(r'\bGAP\b|not (?:yet )?(?:implemented|expressible|modeled|supported)|deferred|best.effort|approximation|simplification|TODO|placeholder', re.I)
for set_code, slug in registry_calls:
    path = ARCANA / 'arcana-cards/src' / set_code / (slug + '.rs')
    source = path.read_text()
    names = re.findall(r'let\s+(?:name|front_name|fire_name)\s*=\s*reg\.interner_mut\(\)\.intern\("((?:[^"\\]|\\.)*)"\)', source)
    names += re.findall(r'name:\s*reg\.interner_mut\(\)\.intern\("((?:[^"\\]|\\.)*)"\)', source)
    assert len(names) == 1, (path, names)
    assert names[0] not in arcana_by_name, names[0]
    arcana_by_name[names[0]] = {
        'source': str(path.relative_to(ARCANA)),
        'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'gap_marker_lines': [i for i, line in enumerate(source.splitlines(), 1) if re.search(r'\bGAP\b', line)],
        'disclosures': [{'line': i, 'text': line.strip()} for i, line in enumerate(source.splitlines(), 1) if disclosure.search(line)],
    }
allowlist = {line.strip() for line in (ARCANA / 'arcana-cards/src/behavioral_allowlist.txt').read_text().splitlines()
             if line.strip() and not line.startswith('#')}

rows = []
for oid, (name, faces) in sorted(identities.items(), key=lambda entry: entry[1][0]):
    required = list(dict.fromkeys(f.get('faceName', f['name']) for f in faces))
    if faces[0]['layout'] == 'meld':
        required = list(dict.fromkeys(required + name.split(' // ')))
    entries = {n: phase_by_name[n.casefold()] for n in required}
    phase_status = 'missing_face' if any(not v for v in entries.values()) else (
        'reported_gap' if any(not c['supported'] for v in entries.values() for c in v) else 'report_claims_supported')
    ledger = [misparses[n.casefold()] for n in required if n.casefold() in misparses]
    r = rustmage_by_id.get(oid)
    r_status = 'missing' if r is None else ('claims_complete' if r['implemented'] and r['provenance']['complete'] else 'explicit_incomplete')
    front_name = faces[0].get('faceName', name).split(' // ')[0]
    a = arcana_by_name.get(front_name)
    rows.append({
        'name': name, 'oracle_id': oid, 'required_faces': required,
        'rustmage': {'status': r_status, 'provenance': r['provenance'] if r else None},
        'phase': {'report_status': phase_status, 'current_source_misparse_flags': ledger,
                  'report_gaps': {n: [gap for c in entries[n] for gap in c.get('gap_details', [])] for n in required
                                  if any(not c['supported'] for c in entries[n])}},
        'arcana': {'registered': a is not None, 'behavioral_probe_allowlisted': front_name in allowlist, **(a or {})},
    })

r_counts = collections.Counter(row['rustmage']['status'] for row in rows)
p_counts = collections.Counter(row['phase']['report_status'] for row in rows)
p_counts['current_ledger_flagged'] = sum(bool(row['phase']['current_source_misparse_flags']) for row in rows)
p_counts['report_supported_but_current_ledger_flagged'] = sum(row['phase']['report_status'] == 'report_claims_supported' and bool(row['phase']['current_source_misparse_flags']) for row in rows)
p_counts['report_clear_and_no_current_ledger_flag_UNVERIFIED'] = sum(row['phase']['report_status'] == 'report_claims_supported' and not row['phase']['current_source_misparse_flags'] for row in rows)
a_counts = {
    'registered': sum(row['arcana']['registered'] for row in rows),
    'absent': sum(not row['arcana']['registered'] for row in rows),
    'registered_with_explicit_GAP_marker': sum(bool(row['arcana'].get('gap_marker_lines')) for row in rows),
    'registered_with_broader_disclosure': sum(bool(row['arcana'].get('disclosures')) for row in rows),
    'registered_without_disclosure_UNVERIFIED': sum(row['arcana']['registered'] and not row['arcana'].get('disclosures') for row in rows),
    'registered_probe_allowlisted': sum(row['arcana']['registered'] and row['arcana']['behavioral_probe_allowlisted'] for row in rows),
}
summary = {
    'standard_snapshot': standard['meta'], 'raw_name_keys': len(standard['data']),
    'unique_deckable_standard_cards': len(rows), 'excluded_meld_results': meld_results,
    'rustmage': dict(r_counts), 'phase': dict(p_counts), 'arcana': a_counts,
    'deepscry': {'complete_count': None, 'reason': 'No public engine source/native binary or card-level conformance inventory found.'},
    'fully_rules_verified_count': {engine: None for engine in ['rustmage', 'phase', 'arcana', 'deepscry']},
    'critical_limit': 'These are evidence classifications, not independently verified full-rules implementation counts. Unknown is not zero.',
}
result = {
    'summary': summary,
    'method': {
        'denominator': 'Standard legal in MTGJSON; deduplicate by Scryfall Oracle ID; omit meld result as separate deckable card; require all faces.',
        'phase': 'All same-name report entries must be supported. Source census flags are an additional screen at a different revision, not independently confirmed defects. The ledger describes model-generated findings and imperfect accuracy.',
        'arcana': 'Count actually called registration functions. Disclosures are a transparent lexical source screen, with line evidence retained. No disclosure does not establish correctness; comments can be stale.',
        'rustmage': 'Join physical definitions by Oracle ID and require implemented=true AND provenance.complete=true. These remain project claims, despite stricter admission requirements.',
    },
    # The frozen Rustmage source is an exported directory, not a Git checkout.
    # git -C there would incorrectly return the enclosing bot repository's HEAD.
    'pins': {'rustmage': rustmage['manifest']['rustmage_revision'], 'phase_source': revision(PHASE), 'phase_published_data': phase_meta, 'arcana': revision(ARCANA)},
    'input_sha256': {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in INPUTS.items()},
    'catalogue_totals_not_complete_counts': {'phase_published_face_entries': phase['total_cards'], 'phase_published_supported_entries': phase['supported_cards'],
                                           'arcana_registration_calls': len(registry_calls), 'rustmage_all_definitions': len(rustmage['cards'])},
    'cards': rows,
}
output = HERE / 'results'
output.mkdir(exist_ok=True)
(output / 'standard-support-audit.json').write_text(json.dumps(result, indent=2) + '\n')
(output / 'standard-support-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
