"""Build the live Hartford encoder using RustMage's bounded runner."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
engine = Path(os.environ.get('RUSTMAGE_ROOT', root / '.local/rustmage')).resolve()
target = root / '.local/live-encoder-target'
subprocess.run([sys.executable, str(engine / 'scripts/resource_guard.py'), '--',
                'cargo', 'build', '--release', '--offline', '--locked', '--manifest-path',
                str(root / 'native/live-encoder/Cargo.toml')], cwd=root,
               env=dict(os.environ, CARGO_TARGET_DIR=str(target)), check=True)
filename = {'linux': 'libpatchwork_live_encoder.so',
            'darwin': 'libpatchwork_live_encoder.dylib',
            'win32': 'patchwork_live_encoder.dll'}[sys.platform]
library = target / 'release' / filename
print(json.dumps(dict(library=str(library), sha256=hashlib.sha256(library.read_bytes()).hexdigest())))
