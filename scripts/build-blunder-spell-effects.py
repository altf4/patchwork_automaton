"""Export the compiled spell programs from a frozen RustMage commit."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


DEFAULT_REVISION = '91a7111f4d2557fb9a7f92c8d194b979c158ba67'
ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / 'scripts/export-blunder-spell-effects.rs'
OUTPUT = ROOT / 'src/patchwork_automaton/data/blunder-spell-effects.json.gz'


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def stage_revision(repo, revision, stage):
    with subprocess.Popen(
        ['git', '-C', str(repo), 'archive', '--format=tar', revision],
        stdout=subprocess.PIPE,
    ) as archive:
        with tarfile.open(fileobj=archive.stdout, mode='r|') as source:
            source.extractall(stage, filter='data')
        if archive.wait() != 0:
            raise RuntimeError(f'Unable to archive RustMage commit {revision}')
    example = stage / 'examples/export_blunder_effects.rs'
    example.parent.mkdir(exist_ok=True)
    shutil.copyfile(EXPORTER, example)


def write_asset(raw, revision, catalogue_sha256, output):
    asset = {
        **json.loads(raw.read_bytes()),
        'format': 1,
        'rustmage_revision': revision,
        'catalogue_sha256': catalogue_sha256,
    }
    encoded = json.dumps(
        asset, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
    ).encode('utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            with gzip.GzipFile(fileobj=temporary, filename='', mode='wb', mtime=0) as compressed:
                compressed.write(encoded)
            temporary.close()
            pending.chmod(0o644)
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
    return len(asset['cards'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rustmage_repo', type=Path)
    parser.add_argument('--revision', default=DEFAULT_REVISION)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--target-dir', type=Path, help='Reuse a Cargo build cache')
    args = parser.parse_args()
    revision = git(args.rustmage_repo, 'rev-parse', '--verify', args.revision + '^{commit}').decode().strip()
    with tempfile.TemporaryDirectory(prefix='rustmage-blunder-export-') as temporary:
        stage = Path(temporary)
        stage_revision(args.rustmage_repo, revision, stage)
        catalogue = stage / 'data/catalogue-identities.json'
        catalogue_sha256 = hashlib.sha256(catalogue.read_bytes()).hexdigest()
        env = os.environ.copy()
        env['CARGO_TARGET_DIR'] = str(args.target_dir.resolve() if args.target_dir else stage / 'target')
        raw = stage / 'blunder-spell-effects.json'
        subprocess.run(
            [sys.executable, 'scripts/resource_guard.py', '--report', str(stage / 'resource-report.json'),
             '--', 'cargo', 'run', '--locked', '--example', 'export_blunder_effects', '--', str(raw)],
            cwd=stage, env=env, check=True,
        )
        count = write_asset(raw, revision, catalogue_sha256, args.output)
    print(f'Wrote {count:,} RustMage spell definitions to {args.output}')


if __name__ == '__main__':
    main()
