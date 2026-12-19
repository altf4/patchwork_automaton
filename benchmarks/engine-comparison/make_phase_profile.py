"""Build a separate instrumented driver against the existing optimized engine.

This is diagnostic: driver LTO is disabled to avoid repeating the long release
link. Original matched benchmark binaries and measurements remain unchanged.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
BUILD = Path('/tmp/mtg-engine-benchmark-build/phase')
OUT = BUILD.parent / 'phase-profile'
OUT.mkdir(exist_ok=True)
source = (HERE / 'phase.rs').read_text()

def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)

replace('fn game(db:&CardDatabase,payload:&DeckPayload,seed:u64,trace:bool)->GameRecord {',
        'fn game(db:&CardDatabase,payload:&DeckPayload,seed:u64,trace:bool,mode:&str)->GameRecord {\n    let setup_start=std::time::Instant::now();')
replace('    loop {\n        if let Some(end)',
        '    add_time("setup",setup_start.elapsed().as_nanos());\n    loop {\n        if let Some(end)')
replace('        let legal=engine::ai_support::legal_actions_for_viewer(&s,actor).0;',
        '''        let legal=timed("legal_actions",||{
            if mode=="flat_simulation" {
                engine::ai_support::flat_priority_actions(&s)
            } else {
                engine::ai_support::legal_actions_for_viewer(&s,actor).0
            }
        });''')
replace('        let view=filter_state_for_viewer(&s,actor);',
        '        let view=timed("private_view",||filter_state_for_viewer(&s,actor));')
replace('        let a=choose(&view,actor,&legal);',
        '        let a=timed("policy",||choose(&view,actor,&legal));')
replace('        apply(&mut s,actor,a.clone()).unwrap_or_else(|e|panic!("seed={seed}, decision={}, action={a:?}: {e:?}",row.decisions));',
        '''        timed("apply",||{
            let result=if mode=="baseline" {apply(&mut s,actor,a.clone())}
                       else {engine::game::engine::apply_for_simulation(&mut s,actor,a.clone())};
            result.unwrap_or_else(|e|panic!("seed={seed}, decision={}, action={a:?}: {e:?}",row.decisions));
        });
        timed("drop_private_view",||drop(view));''')
replace('    run("phase",|seed,trace|game(&db,&payload,seed,trace));',
        '''    let mode=std::env::var("PHASE_PROFILE_MODE").unwrap_or("baseline".into());
    assert!(["baseline","simulation","flat_simulation"].contains(&mode.as_str()));
    run("phase",|seed,trace|game(&db,&payload,seed,trace,&mode));
    PROFILE.with(|p|eprintln!("{}",serde_json::json!({"mode":mode,"nanoseconds":*p.borrow(),"diagnostic_driver_lto":false})));''')
source += '''
thread_local! { static PROFILE: std::cell::RefCell<std::collections::BTreeMap<&'static str,u128>> = Default::default(); }
fn add_time(label:&'static str,nanos:u128) { PROFILE.with(|p|*p.borrow_mut().entry(label).or_default()+=nanos); }
fn timed<T>(label:&'static str,f:impl FnOnce()->T)->T {
    let start=std::time::Instant::now();let result=f();add_time(label,start.elapsed().as_nanos());result
}
'''
(OUT / 'main.rs').write_text(source)
shutil.copy2(HERE / 'common.rs', OUT / 'common.rs')

fingerprints = BUILD / 'target/release/.fingerprint'
root = json.loads(next(fingerprints.glob('bench-phase-*/bin-bench-phase.json')).read_text())
externs = {}
for _, name, _, expected in root['deps']:
    matching = [p for p in fingerprints.glob('*/lib-' + name)
                if int.from_bytes(bytes.fromhex(p.read_text().strip()), 'little') == expected]
    assert len(matching) == 1, (name, matching)
    artifact_hash = matching[0].parent.name.rsplit('-', 1)[1]
    externs[name] = BUILD / 'target/release/deps' / ('lib' + name + '-' + artifact_hash + '.rlib')
    assert externs[name].exists()
command = ['rustc', str(OUT / 'main.rs'), '--edition', '2024', '--crate-name', 'bench_phase_profile',
           '-C', 'opt-level=3', '-C', 'debuginfo=0', '-C', 'lto=off', '-C', 'codegen-units=16',
           '-C', 'panic=unwind', '-C', 'target-cpu=x86-64-v3',
           '-L', 'dependency=' + str(BUILD / 'target/release/deps'), '-o', str(OUT / 'bench-phase-profile')]
for name, path in externs.items():
    command.extend(['--extern', name + '=' + str(path)])
env = dict(os.environ, RUSTUP_HOME='/tmp/mtg-engine-bench-rustup', RUSTUP_TOOLCHAIN='1.99.0')
with (OUT / 'build.log').open('w') as log:
    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
(OUT / 'build-command.json').write_text(json.dumps({'command': command, 'exit_code': result.returncode}, indent=2) + '\n')
print(json.dumps({'diagnostic_build_exit': result.returncode, 'directory': str(OUT)}))
raise SystemExit(result.returncode)
