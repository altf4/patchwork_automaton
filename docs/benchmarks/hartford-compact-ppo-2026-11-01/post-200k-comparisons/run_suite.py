"""Sequential, separately persisted, read-only post-training comparisons."""
import pathlib,subprocess,sys,json,hashlib
from datetime import datetime,timezone
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'project/src'))
from patchwork_automaton.rl.hartford_evaluation import atomic_json
provenance=json.loads((ROOT/'provenance.json').read_text())
def verify():
 for name,want in provenance['files'].items():
  with (ROOT/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==want,name
verify()
for name,script in (('pair','evaluate_pair.py'),('baseline','evaluate_baselines.py')):
 atomic_json(ROOT/'progress.json',dict(phase=name,status='running',started_at=datetime.now(timezone.utc).isoformat()))
 subprocess.run([sys.executable,'-u',str(ROOT/name/script)],check=True)
 verify()
atomic_json(ROOT/'progress.json',dict(phase='complete',status='complete',finished_at=datetime.now(timezone.utc).isoformat(),games=7600))
atomic_json(ROOT/'summary.json',dict(status='complete',games=7600,pair=json.loads((ROOT/'pair/results/summary.json').read_text()),baseline=json.loads((ROOT/'baseline/results/summary.json').read_text()),all_training_source_engine_checkpoint_hashes_unchanged=True))
