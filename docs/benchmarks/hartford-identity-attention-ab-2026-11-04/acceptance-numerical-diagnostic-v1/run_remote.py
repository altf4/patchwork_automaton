"""Run the read-only probe using exactly the launch-authorized SSH/environment."""
import json
from pathlib import Path
import shlex
import subprocess

root=Path(__file__).resolve().parent
launch=json.loads((root.parent/'launch.json').read_text())
remote=launch['remote']
command='source '+shlex.quote(remote['environment_source'])+' && cd '+shlex.quote(remote['working_directory'])
command+=' && env '+shlex.join([k+'='+str(v) for k,v in remote['environment_overrides'].items()])
command+=' '+shlex.quote(remote['venv_python'])+' -'
completed=subprocess.run(remote['ssh_argv_prefix']+['bash -c '+shlex.quote(command)],
    input=(root/'probe.py').read_text(),text=True,capture_output=True,timeout=240)
(root/'stdout.json').write_text(completed.stdout)
(root/'stderr.log').write_text(completed.stderr)
print(json.dumps(dict(returncode=completed.returncode,stdout=str(root/'stdout.json'),stderr=str(root/'stderr.log'))))
if completed.returncode:
    print(completed.stderr[-5000:]);raise SystemExit(completed.returncode)
result=json.loads(completed.stdout)
print(json.dumps({k:result[k] for k in ('comparisons','repeats','deterministic_gpu','weights','unchanged_checkpoint_hashes')},indent=2))
