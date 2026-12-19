"""Read-only validation of the complete original panel with repaired comparison."""
import fcntl, hashlib, json, sys
from pathlib import Path
s=json.load(sys.stdin);launch=s['launch'];root=Path(launch['evaluations']['control-vs-parent']['output'])
ns={'__name__':'repaired_validation','__file__':launch['evaluations']['control-vs-parent']['script']}
exec(compile(s['evaluator'],ns['__file__'],'exec'),ns)
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
with (root/'run.lock').open('r') as lock:
    fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    manifest=ns['input_manifest'](launch,'control-vs-parent')
    planned=ns['schedule'](manifest['config'],HARTFORD_DECKS,manifest['models']['parent']['sha256'])
    manifest['schedule_sha256']=ns['value_sha'](planned)
    if manifest!=ns['read'](root/'manifest.json') or planned!=ns['read'](root/'schedule.json'):raise ValueError('Original manifest mismatch')
    files={str(p):ns['sha'](p) for p in root.rglob('*') if p.is_file()}
    failures={str(p):ns['sha'](p) for p in (root/'failures').glob('*.json')}
    if len(failures)!=1:raise ValueError('Unexpected failures')
    rows=ns['load_results'](root,planned,allowed_failures=failures)
    ns['verify_handoffs'](root,planned,rows)
    if len(rows)!=10000 or set(rows)!={r['index'] for r in planned}:raise ValueError('Incomplete retained outcomes')
    ns['verify_files'](files)
    print(json.dumps({'passed':True,'games':len(rows),'source_text_sha256':hashlib.sha256(s['evaluator'].encode()).hexdigest(),
       'all_original_panel_files_unchanged':len(files),'manifest_sha256':ns['sha'](root/'manifest.json'),
       'seed_min':min(r['seed'] for r in rows.values()),'seed_max':max(r['seed'] for r in rows.values()),
       'game_jobs_launched':0,'games_replayed':0,'known_original_failures_preserved':failures}))
