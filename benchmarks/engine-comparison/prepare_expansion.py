"""Prepare isolated adapters; never execute games on the build machine."""
import argparse
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('ENGINE_SOURCE_ROOT','/tmp/mtg-engine-expansion-20261109'))
ROOT=Path(os.environ.get('ENGINE_BUILD_ROOT',str(HERE.parents[1]/'.local/engine-comparison-expansion')))
DEPS={
 'cantrip': [('cantrip-engine','crates/cantrip-engine'),('cantrip-ai','crates/cantrip-ai'),('cantrip-obs','crates/cantrip-obs')],
 'mtg-zero': [('engine','engine'),('card_ir','card_ir')],
 'forge-rules-rs': [('forge-engine','forge-engine'),('forge-script','forge-script'),('forge-types','forge-types')],
 'kiln': [('kiln-engine','crates/kiln-engine'),('kiln-types','crates/kiln-types')],
 'ichor': [('mtgsim','mtgsim')],
 'ironsmith': [('ironsmith-engine','crates/ironsmith-engine')],
 'mtg-kernel': [('mtg-kernel','mtg-kernel')],
 'scutemob': [('mtg-engine','crates/engine'),('mtg-simulator','crates/simulator'),('mtg-view-model','crates/view-model')],
 'deckmasters': [('deckmaste_engine','crates/deckmaste_engine'),('deckmaste_card','crates/deckmaste_card'),('deckmaste_core','crates/deckmaste_core'),('deckmaste_plugin','crates/deckmaste_plugin')],
 'manabrew': [('manabrew-engine','manabrew-rs/crates/manabrew-engine'),('forge-foundation','manabrew-rs/crates/forge-foundation'),('forge-carddb','manabrew-rs/crates/forge-carddb')],
}
p=argparse.ArgumentParser();p.add_argument('engine',choices=DEPS);args=p.parse_args()
dst=ROOT/args.engine
(dst/'src').mkdir(parents=True,exist_ok=True)
deps='\n'.join(f'{name} = {{ path = "{SOURCE/args.engine/path}" }}' for name,path in DEPS[args.engine])
if args.engine=='mtg-kernel': deps=deps.replace(' }', ', features = ["limited-fdn-fixtures"] }')
if args.engine=='ichor': deps+='\nrand = "0.9"'
if args.engine=='deckmasters': deps+='\nrand = "0.10"\nrand_chacha = "0.10"'
if args.engine=='manabrew': deps+='\nrand = "0.8"'
(dst/'Cargo.toml').write_text(f'''[package]
name = "bench-{args.engine}"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
{deps}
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
(dst/'src/common.rs').write_bytes((HERE/'common.rs').read_bytes())
(dst/'src/main.rs').write_bytes((HERE/(args.engine+'.rs')).read_bytes())
if args.engine in ('scutemob','deckmasters') and not (dst/'Cargo.lock').exists():
    (dst/'Cargo.lock').write_bytes((SOURCE/args.engine/'Cargo.lock').read_bytes())
if args.engine=='deckmasters':
    (dst/'src/plugin-path.txt').write_text(str(SOURCE/'deckmasters/plugins'))
if args.engine=='manabrew' and not (dst/'Cargo.lock').exists():
    (dst/'Cargo.lock').write_bytes((SOURCE/'manabrew/Cargo.lock').read_bytes())
if args.engine=='ironsmith':
    # Reuse the upstream handwritten definitions verbatim apart from imports.
    # Its optional definitions feature currently references cfg-disabled parser APIs.
    for name in ['basic_mountain','lightning_bolt']:
        source=(SOURCE/'ironsmith/crates/ironsmith-engine/src/cards/definitions'/f'{name}.rs').read_text()
        source=source.split('#[cfg(')[0].replace('super::CardDefinitionBuilder','ironsmith::cards::builders::CardDefinitionBuilder').replace('crate::','ironsmith::')
        (dst/'src'/f'{name}.rs').write_text(source)
if args.engine in ('forge-rules-rs','manabrew'):
    for f in (HERE/'forge-fixtures').glob('*.txt'): (dst/'src'/f.name).write_bytes(f.read_bytes())
if args.engine=='mtg-zero':
    doc=json.loads((SOURCE/'mtg-zero/data/cards/powerlsv.ir.json').read_text())
    # Preserve the upstream cube and add ordinary vanilla card-data fixtures.
    for name,generic,power,toughness,subtypes in [('Goblin Piker',1,2,1,['Goblin','Warrior']),('Hill Giant',3,3,3,['Giant'])]:
        if any(c['name']==name for c in doc['cards']): continue
        doc['cards'].append({'name':name,'oracle_id':None,'printing':{
            '$t':'CardPrinting','name':name,'card_types':['Creature'],'supertypes':[],
            'subtypes':subtypes,'type_line':'Creature — '+' '.join(subtypes),
            'mana_cost':{'$t':'ManaCost','generic':generic,'colored':[['R',1]]},
            'mana_cost_str':f'{{{generic}}}{{R}}','power':power,'toughness':toughness}})
    (dst/'src/cards.json').write_text(json.dumps(doc))
if args.engine=='mtg-kernel':
    base=SOURCE/'mtg-kernel/data/cards_v1.json'
    base_backup=base.with_suffix('.upstream.json')
    if base_backup.exists(): base.write_bytes(base_backup.read_bytes())
    # Use the upstream additive fixture catalog. The frozen base registry is
    # also an ML feature identity and must retain its original bytes.
    path=SOURCE/'mtg-kernel/data/limited/fdn_v1/cards_v1.json'
    backup=path.with_suffix('.upstream.json')
    if not backup.exists(): backup.write_bytes(path.read_bytes())
    doc=json.loads(backup.read_text())
    fixtures=[]
    for name,generic,power,toughness,subtypes in [('Goblin Piker',1,2,1,['Goblin','Warrior']),('Hill Giant',3,3,3,['Giant'])]:
        if any(c['name']==name for c in doc['cards']): continue
        fixtures.append({'name':name,'engine_capability':'full','mana_cost':f'{{{generic}}}{{R}}',
          'mana_value':generic+1,'colors':['R'],'types':['Creature'],'subtypes':subtypes,
          'supertypes':[],'power':power,'toughness':toughness,'is_land':False,
          'produces_mana':[],'decks':['Benchmark fixture'],'sideboard_only':False,
          'complexity':'simple','mechanics':[]})
    doc['cards'].extend(fixtures)
    path.write_text(json.dumps(doc))
    (dst/'vanilla-card-fixtures.json').write_text(json.dumps(fixtures,indent=2))
print(dst)
