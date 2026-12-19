"""Prepare isolated native benchmark crates without changing production engines."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path('/tmp/mtg-engine-benchmark-build'))
p.add_argument('--engine', choices=['rustmage', 'phase', 'arcana'])
args=p.parse_args()
here=Path(__file__).resolve().parent
sources={
    'rustmage':here.parents[1]/'.local/direct-standard/rustmage-e732a4bb4277',
    'phase':Path('/tmp/phase-evaluation-20261108'),
    'arcana':Path('/tmp/arcana-evaluation-20261108'),
}
# Phase's workspace requests unstable Cargo codegen-backend selection for its
# developer profile. Native benchmark uses stable rustc + LLVM uniformly.
# Remove only those manifest keys in the disposable source checkout.
phase=sources['phase']/'Cargo.toml'
raw=phase.read_text()
if not phase.with_suffix('.toml.original').exists(): phase.with_suffix('.toml.original').write_text(raw)
if args.engine in (None, 'phase'):
    phase.write_text('\n'.join(line for line in raw.splitlines() if not line.startswith('cargo-features =') and not line.startswith('codegen-backend ='))+'\n')
deps={
 'rustmage':f'rustmage = {{ path = "{sources["rustmage"]}" }}',
 'phase':f'engine = {{ package = "phase-engine", path = "{sources["phase"]}/crates/engine" }}',
 'arcana': f'arcana-core = {{ path = "{sources["arcana"]}/arcana-core" }}\narcana-cards = {{ path = "{sources["arcana"]}/arcana-cards" }}\narcana-ai = {{ path = "{sources["arcana"]}/arcana-ai" }}\nrand = "0.8"\nrand_chacha = "0.3"',
}
for engine,dep in deps.items():
    if args.engine and args.engine != engine: continue
    dst=args.root/engine
    (dst/'src').mkdir(parents=True,exist_ok=True)
    (dst/'Cargo.toml').write_text(f'''[package]
name = "bench-{engine}"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
{dep}
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 16
debug = 0
strip = true
panic = "unwind"
''')
    (dst/'src/common.rs').write_bytes((here/'common.rs').read_bytes())
    source=here/(engine+'.rs')
    if source.exists(): (dst/'src/main.rs').write_bytes(source.read_bytes())
fixture=json.loads(gzip.decompress((sources['phase']/'crates/engine/tests/fixtures/integration_cards.json.gz').read_bytes()))
tiny={n:fixture[n] for n in ['mountain','lightning bolt','goblin piker','hill giant']}
if args.engine in (None, 'phase'):
    (args.root/'phase-cards.json').write_text(json.dumps(tiny))
print(json.dumps({'build_root':str(args.root),'sources':{k:str(v) for k,v in sources.items()},'phase_fixture_sha256':hashlib.sha256((args.root/'phase-cards.json').read_bytes()).hexdigest()},indent=2))
