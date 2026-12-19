"""Run an explicit recovery script through the launch's approved SSH argv."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

BASE = Path(__file__).resolve().parent.parent
launch = json.loads((BASE / 'launch.json').read_text())
script = Path(sys.argv[1])
payload = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else {'launch': launch}
env = launch['environment']
command = shlex.join(['env', *[f'{k}={v}' for k,v in env.items()],
    launch['remote']['venv_python'], '-c', script.read_text()])
result = subprocess.run(launch['remote']['ssh_argv_prefix'] + [command], input=json.dumps(payload),
    text=True, capture_output=True, timeout=1200)
prefix = BASE / 'handoff-recovery-v1' / script.stem
prefix.with_suffix('.stderr.log').write_text(result.stderr)
prefix.with_suffix('.stdout.json').write_text(result.stdout)
if result.returncode:
    print(result.stderr[-8000:])
    raise SystemExit(result.returncode)
value = json.loads(result.stdout)
print(json.dumps(value.get('summary', value), indent=2))
