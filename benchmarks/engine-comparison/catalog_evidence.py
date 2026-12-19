"""Read catalog evidence only; never compile or execute an engine.

Counts below describe records, exact-name matches and project-authored markers.
They are deliberately not labeled independently verified rules implementations.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--standard-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    baseline = json.loads(read(args.standard_audit))
    standard = baseline['cards']
    standard_names = {card['name'] for card in standard}
    source = args.source
    zero = json.loads(read(source / 'mtg-zero/data/cards/powerlsv.ir.json'))['cards']
    zero_ids = {card['oracle_id'] for card in zero if card.get('oracle_id')}
    zero_names = {card['name'] for card in zero}

    kiln = []
    for path in sorted((source / 'kiln/cards/defs').glob('*.yaml')):
        match = re.search(r'^card:\s*(.+)$', read(path), re.M)
        assert match, path
        kiln.append({'name': match.group(1).strip('"\''), 'source': str(path.relative_to(source / 'kiln'))})

    registry = read(source / 'ichor/mtgsim/src/cards/registry.rs')
    registry = registry.split('pub fn default_registry() -> Self {', 1)[1].split('pub fn performance_pool', 1)[0]
    ichor = set(re.findall(r'registry\.register\(\s*"([^"]+)"', registry))

    scute = []
    for path in sorted((source / 'scutemob/crates/card-defs/src/defs').glob('*.rs')):
        if path.name == 'mod.rs':
            continue
        text = read(path)
        match = re.search(r'\bname:\s*"((?:[^"\\]|\\.)*)"', text)
        assert match, path
        markers = re.findall(r'\bcompleteness:\s*Completeness::(\w+)', text)
        assert len(markers) <= 1, (path, markers)
        scute.append({'name': json.loads('"' + match.group(1) + '"'),
                      'marker': markers[0].lower() if markers else 'complete_by_default',
                      'source': str(path.relative_to(source / 'scutemob'))})

    kernel = {}
    for relative in ['cards_v1.json', 'limited/fdn_v1/cards_v1.json',
                     'standard/magezero_v1/cards_v1.json', 'eternal_v1/cards_v1.json']:
        cards = json.loads(read(source / 'mtg-kernel/data' / relative))['cards']
        kernel[relative] = {'records': len(cards),
                            'project_capability_markers': dict(collections.Counter(c.get('engine_capability') for c in cards)),
                            'standard_exact_name_matches': len({c['name'] for c in cards} & standard_names)}

    canon = []
    for directory in ['plugins/builtin/cards', 'plugins/canon/cards']:
        for path in sorted((source / 'deckmasters' / directory).glob('*.ron')):
            names = re.findall(r'\bname:\s*"((?:[^"\\]|\\.)*)"', read(path))
            canon.append({'source': str(path.relative_to(source / 'deckmasters')),
                          'name_fields': [json.loads('"' + name + '"') for name in names]})

    report = {
        'scope': 'Static catalog and project-marker evidence only. No added benchmark fixtures included. No independent full-rules conformance count is established.',
        'standard_snapshot': baseline['summary']['standard_snapshot'],
        'standard_deckable_oracle_cards': len(standard),
        'matching_limit': 'Exact-name matches are inventory evidence, not a complete multi-face coverage audit or proof of rules correctness.',
        'fully_rules_verified_count': None,
        'mtg-zero': {'catalog_records': len(zero),
                     'standard_matches_by_oracle_id_or_exact_name': sum(c['oracle_id'] in zero_ids or c['name'] in zero_names for c in standard)},
        'kiln': {'yaml_card_definitions': len(kiln),
                 'unique_definition_names': len({r['name'] for r in kiln}),
                 'standard_exact_name_matches_in_yaml': len({r['name'] for r in kiln} & standard_names),
                 'note': 'Excludes implicit basic-land support. File presence alone does not establish verified/parsed status.'},
        'ichor': {'default_registry_names': len(ichor),
                  'standard_exact_name_matches': len(ichor & standard_names),
                  'note': 'Registry includes synthetic fixtures; total is not a count of real cards with full conformance.'},
        'scutemob': {'definition_records': len(scute),
                     'project_markers': dict(collections.Counter(r['marker'] for r in scute)),
                     'standard_exact_name_matches': sum(r['name'] in standard_names for r in scute),
                     'standard_project_markers': dict(collections.Counter(r['marker'] for r in scute if r['name'] in standard_names))},
        'mtg-kernel': {'catalogs': kernel,
                       'note': 'Raw definition records include tokens and face fixtures. Optional catalogs are build variants; do not sum these as unique fully implemented cards.'},
        'deckmasters': {'builtin_and_canon_card_files': len(canon),
                        'note': 'File count only. Face and token name fields are retained as evidence, not promoted to a rules-support count.'},
        'records': {'kiln': kiln, 'ichor': sorted(ichor), 'scutemob': scute, 'deckmasters': canon},
        'input_sha256': hashes,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['records', 'input_sha256']}, indent=2))


if __name__ == '__main__':
    main()
