"""Build the standalone replay converter under the shared 6 GiB Rust guard."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
target = root / '.local/replay-converter-target'
engine = Path(os.environ.get('RUSTMAGE_ROOT', root / '.local/rustmage'))
subprocess.run([sys.executable, str(engine / 'scripts/resource_guard.py'), '--',
                'cargo', 'build', '--release', '--offline', '--locked', '--manifest-path',
                str(root / 'native/replay-converter/Cargo.toml')], cwd=root,
               env=dict(os.environ, CARGO_TARGET_DIR=str(target)), check=True)
binary = target / 'release/patchwork-replay-converter'
library = target / 'release' / {'linux':'libpatchwork_replay_converter.so',
    'darwin':'libpatchwork_replay_converter.dylib','win32':'patchwork_replay_converter.dll'}[sys.platform]
print(json.dumps(dict(binary=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    playback_library=str(library), playback_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())))
