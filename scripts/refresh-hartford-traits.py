#!/usr/bin/env python3
"""Refresh an existing Hartford packer config while preserving its learned card IDs.

Run in the same Python project as the original encoder, with the refreshed
feature loader installed. The CSV's name column is a coverage check only.
It never contributes new vocabulary entries, weights or game information.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def validate_cards(config, names):
    columns = config['encoder']['base']['trait_features']
    required = [columns.index(k) for k in ('metadata_known', 'implemented', 'rules_known')]
    failures = []
    for name in sorted(names):
        key = config['aliases'].get(name, name)
        row = config['traits'].get(key)
        if (row is None or len(row) != len(columns)
                or not all(row[i] == 1 for i in required)
                or config['mana_values'].get(key) is None):
            failures.append(name)
    if failures:
        raise ValueError(f'{len(failures)} cards lack implemented rules or mana in this export: {failures[:20]}')


def refresh(previous, names):
    from patchwork_automaton.replay.converter_config import configuration
    from patchwork_automaton.replay.hartford_native_features import NativeEncoder

    old = previous['encoder']
    cards = old['cards']
    encoder = NativeEncoder(cards)
    manifest = json.loads(json.dumps(encoder.manifest()))
    if manifest['cards'] != cards or len(set(cards)) != len(cards):
        raise ValueError('Learned ID order changed')
    if any(encoder.base.identity_id(n) != i for i, n in enumerate(cards, 1)):
        raise ValueError('Aliases remap a learned ID')
    if manifest['fingerprint'] == old['fingerprint']:
        raise ValueError('Feature fingerprint did not change')
    # Avoid unintentionally regenerating Arena-specific semantics, which are
    # not part of this update. All non-card input fields must agree exactly.
    live = json.loads(json.dumps(configuration(cards, live=True)))
    result = dict(previous, encoder=manifest)
    for field, value in live.items():
        if field in ('traits', 'aliases', 'mana_values'):
            result[field] = value
        elif field != 'encoder' and previous[field] != value:
            raise ValueError(f'Incompatible feature layout: {field}')
    for field in ('representation', 'feature_spec', 'action_semantics', 'runtime_projection'):
        if old.get(field) != manifest.get(field):
            raise ValueError(f'Incompatible encoder: {field}')
    if manifest['base']['trait_features'] != old['base']['trait_features']:
        raise ValueError('Trait column layout changed')
    validate_cards(result, names)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', required=True, type=Path)
    p.add_argument('--traits', required=True, type=Path)
    p.add_argument('--required-cards', required=True, type=Path, help='CSV with a name column')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.encoder, args.traits, args.required_cards)}:
        p.error('Select a new output path to preserve existing input files')
    os.environ['PATCHWORK_CARD_TRAITS'] = str(args.traits.resolve(strict=True))
    with args.required_cards.open(encoding='utf-8-sig', newline='') as stream:
        names = {r['name'] for r in csv.DictReader(stream)}
    if not names or '' in names:
        p.error('Provide nonempty visible card names')
    original = json.loads(args.encoder.read_bytes())
    result = refresh(original, names)
    encoded = json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(args.output.suffix + '.partial')
    temporary.write_bytes(encoded)
    temporary.replace(args.output)
    print(json.dumps(dict(checked_names=len(names), learned_ids=len(result['encoder']['cards']),
                          original_fingerprint=original['encoder']['fingerprint'],
                          fingerprint=result['encoder']['fingerprint'],
                          config_sha256=hashlib.sha256(encoded).hexdigest(),
                          traits=result['encoder']['base']['card_traits']), indent=2))


if __name__ == '__main__':
    main()
