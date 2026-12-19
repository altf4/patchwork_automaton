"""Freeze static feature dictionaries for the standalone Rust replay converter.

This runs once before conversion; Rust performs all per-capture projection,
state reconstruction, feature encoding, packing and NumPy I/O.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from patchwork_automaton.replay import hartford_native_features as native
from patchwork_automaton.replay.converter_config import configuration


def export(source, output):
    mapping = json.load(gzip.open(source / "arena-card-map.json.gz", "rt"))
    config = configuration(native.catalog(mapping.values()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(',', ':'))+'\n')
    print(json.dumps(dict(path=str(output), sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                         feature_fingerprint=config['encoder']['fingerprint'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
