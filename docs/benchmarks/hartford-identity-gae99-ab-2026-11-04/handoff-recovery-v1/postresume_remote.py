import hashlib,json,sys
from pathlib import Path
launch=json.load(sys.stdin)['launch'];base=Path(launch['output'])
def read(p):return json.loads(p.read_text()) if p.exists() else None
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
root=base/'control-vs-parent'
attempts=[(p,read(p)) for p in sorted((root/'attempts').glob('*.json'))]
latest=attempts[-1][1]
summary=read(root/'summary.json')
reaudit=read(Path(launch['control'])/'training-reaudit.json')
value={'guard':read(Path(launch['guard'])/'guard-status.json'),'phase':read(base/'progress.json'),
 'retained_panel_attempt':latest,'retained_panel_complete':bool(summary and summary.get('status')=='complete'),
 'retained_panel_manifest_sha256':sha(root/'manifest.json'),'original_training_audit_sha256':sha(launch['training_audit']),
 'training_reaudit_passed':bool(reaudit and reaudit.get('passed')),
 'panels':{name:{'games':len(list((Path(p['output'])/'games').glob('*.json'))),
 'progress':read(Path(p['output'])/'progress.json')} for name,p in launch['evaluations'].items()}}
print(json.dumps(value))
