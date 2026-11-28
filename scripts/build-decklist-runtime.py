"""Build the opt-in decklist runtime from the pinned schema-227 control runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / 'native/decklist-visibility'
REVISION = '91a7111f4d2557fb9a7f92c8d194b979c158ba67'
CONTROL_PATCH = '9f9dd28dd2cc64ad0f91e51e7268b2b51a444ee500a5a20cfeab88c4b696e99f'
CONTROL_PIN = 'b1a85176cf27731cf178ec498ca34e94096eb527044751a3908d913680273396'
MODULE = 'crates/engine/src/engine_decklists.rs'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_base(base):
    if digest(base / 'runtime-pin.json') != CONTROL_PIN:
        raise ValueError('Expected the pinned schema-227 tactical control runtime')
    pin = json.loads((base / 'runtime-pin.json').read_text())
    if pin['revision'] != REVISION or pin['files']['rustmage-source.patch'] != CONTROL_PATCH:
        raise ValueError('Control runtime revision or patch differs')
    for name, expected in pin['files'].items():
        if digest(base / name) != expected:
            raise ValueError(f'Control runtime hash mismatch for {name}')
    return pin


def package(base, output, source, library, report):
    pin = verify_base(base)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'runtime'
        stage.mkdir()
        for name in ('data/observation-schema.txt', 'data/catalogue-identities.json',
                     'data/decks/hartford-standard.json', 'libpatchwork_replay_converter.so'):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, stage / name)
        (stage / 'python').mkdir()
        shutil.copyfile(source / 'python/rustmage.py', stage / 'python/rustmage.py')
        shutil.copyfile(library, stage / 'librustmage.so')
        shutil.copyfile(report, stage / 'rustmage-build-report.json')
        # The complete patch reproduces this engine directly from REVISION.
        subprocess.run(['git', 'add', '--intent-to-add', MODULE], cwd=source, check=True)
        (stage / 'rustmage-source.patch').write_bytes(subprocess.check_output(
            ['git', 'diff', '--binary', REVISION], cwd=source))
        pin.update(decklist_visibility=1, control_runtime_sha256=CONTROL_PIN,
                   control_runtime_files=pin['files'].copy(),
                   rustc=subprocess.check_output(['rustc', '--version'], cwd=source, text=True).strip())
        pin['files'] = {name: digest(stage / name) for name in sorted(pin['files'])}
        (stage / 'runtime-pin.json').write_text(json.dumps(pin, indent=2, sort_keys=True) + '\n')
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rustmage', type=Path, required=True, help='Local RustMage git repository')
    parser.add_argument('--base-runtime', type=Path, required=True, help='Schema-227 tactical control runtime')
    parser.add_argument('--output', type=Path, default=ROOT / '.local/decklist-runtime')
    args = parser.parse_args()
    output = args.output.resolve()
    base = args.base_runtime.resolve()
    if output.exists():
        raise FileExistsError(output)
    verify_base(base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='decklist-build-', dir=output.parent) as tmp:
        work = Path(tmp)
        source = work / 'source'
        subprocess.run(['git', 'clone', '--no-checkout', '--local', str(args.rustmage.resolve()),
                        str(source)], check=True)
        subprocess.run(['git', 'checkout', '--detach', REVISION], cwd=source, check=True)
        for patch in (base / 'rustmage-source.patch', OVERLAY / 'rustmage.patch'):
            subprocess.run(['git', 'apply', str(patch)], cwd=source, check=True)
        shutil.copyfile(OVERLAY / 'engine_decklists.rs', source / MODULE)
        target = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / '.local/decklist-target')).resolve()
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_PROFILE_RELEASE_OPT_LEVEL='1',
                   CARGO_PROFILE_RELEASE_CODEGEN_UNITS='64', CARGO_PROFILE_RELEASE_LTO='off')
        report = work / 'build.json'
        subprocess.run([sys.executable, 'scripts/resource_guard.py', '--report', str(report),
                        '--', 'cargo', 'build', '--offline', '--locked', '--release', '--lib'],
                       cwd=source, env=env, check=True)
        package(base, output, source, target / 'release/librustmage.so', report)
    print(output)


if __name__ == '__main__':
    main()
