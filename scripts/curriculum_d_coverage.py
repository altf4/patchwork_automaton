"""Run D's native reward diagnostics on a newly frozen curriculum checkpoint."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile


IMITATION = '8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971'
MANIFEST = '0c7ef5c6a981dc4e11ea804d66369503a837702ac3113620aa405a88f2d056ff'
DIAGNOSTIC_FILES = {
    'experiment_d_diagnostic.py': '160158bfb891c4a4d7c2f2d023cdfb506ca2c1e74f12d488d13d0650a08f70ac',
    'experiment_d_diagnostic_targeted.py': '62cdd9bf8a38f575029372af637d3bb8e7455fc8572c83852c9eb19c2f10f96e',
    'experiment_d_diagnostic_guided.py': '07b181dd86aa4dd8ffd90e8c3edc66c6820e660a496838f4ae56f6c6a0d89a19',
    'report_experiment_d_coverage.py': '515930dc8d05273d942dd39ada50a597bea13309ea0783e4b02a69f6da111e42',
}
# D's two witnessed, unmodified registered deals (archived receipts/guided-2-deals.json).
# Only request these if the same profile is still missing under the new policy.
EXPLICIT_DEALS = [
    dict(variant='a4802add16c31eed', opponent='2ad0b7bedc3b57bd', seed=350120057, starting_player='P0', component='reanimate'),
    dict(variant='a4802add16c31eed', opponent='6c8636a3ecce9e75', seed=350100044, starting_player='P0', component='reanimate'),
]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def seal(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Resume data changed: {path}')
    else:
        atomic(path, data)


def pin(path, value):
    seal(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def stage_diagnostics(output, assets, project, parent_sha):
    """Keep the archived scripts and scorer intact. Bind private launchers to the selected actor."""
    scripts = output / 'diagnostic-code' / 'scripts'
    modified = {}
    for name, digest in DIAGNOSTIC_FILES.items():
        upstream = assets / name
        if sha(upstream) != digest:
            raise ValueError(f'Unrecognized D diagnostic release: {upstream}')
        text = upstream.read_text()
        if name in ('experiment_d_diagnostic.py', 'report_experiment_d_coverage.py'):
            text = text.replace(f'PARENT_SHA = "{IMITATION}"', f'PARENT_SHA = "{parent_sha}"')
            text = text.replace('ROOT = Path(__file__).resolve().parents[1]', f'ROOT = Path({str(project)!r})')
        # The guided proof addresses the selected actor and keeps its own evidence tier.
        text = text.replace('frozen_imitation', 'frozen_curriculum_policy').replace('frozen imitation model', 'frozen curriculum model')
        target = scripts / name
        seal(target, text.encode())
        modified[name] = sha(target)
    pin(output / 'diagnostic-code' / 'provenance.json', dict(original=DIAGNOSTIC_FILES, staged=modified,
        policy_sha256=parent_sha, scorer_project=str(project)))
    return scripts


def remaining_requests(report):
    pending = {}
    for key, entry in report['variants'].items():
        if entry['rule_demonstrated']:
            continue
        if entry['missing_profile_rule'] or entry['failed_noop'] or entry.get('guided_failed_noop'):
            raise ValueError(f'Profile has a missing rule or invalid no-op reward; see coverage for {key}')
        eligible = sorted(set(entry['required_any_of']).intersection(entry['components']))
        if not eligible:
            raise ValueError(f'No eligible component for unverified profile {key}')
        pending[key] = eligible
    return pending


def collect_coverage(root, scripts, parent, parent_sha, catalog, execute, status):
    base = root / 'primary'
    common = ['--catalog', catalog, '--policy', parent, '--workers', '32']
    frozen, guided = [], []

    def run(script, *args):
        execute([sys.executable, '-u', scripts / script, *args], gpu=False)

    def report(wave):
        dest = root / f'report-{wave:03}'
        args = ['--catalog', catalog, '--run', base, '--out', dest]
        for path in frozen:
            args.extend(['--supplement', path])
        for path in guided:
            args.extend(['--guided', path])
        run('report_experiment_d_coverage.py', *args)
        path = dest / 'coverage.json'
        data = read(path)
        if data['pins']['policy_sha256'] != parent_sha or data['totals']['primary_games'] != 4988:
            raise ValueError('Coverage report uses a different policy or primary schedule')
        return path, data

    status('diagnostic_primary')
    if not (base / 'report.json').exists():
        run('experiment_d_diagnostic.py', '--output', base, *common)
    wave = 0
    while True:
        status('diagnostic_report', wave=wave)
        path, data = report(wave)
        if data['all_rules_demonstrated']:
            if data['totals']['rule_demonstrated_families'] != 508 or data['totals']['rule_demonstrated_variants'] != 4987:
                raise ValueError('Coverage receipt has contradictory measured totals')
            return path

        requests = remaining_requests(data)
        if not requests:
            raise ValueError(f'Incomplete report supplied no missing witnesses: {path}')
        wave += 1
        # Screen fresh legal opening deals. Retain the distinction between unassisted
        # witnesses and rules demonstrations achieved by one-seat legal guidance.
        guide = wave >= 3 and wave % 2 == 1
        sub = root / (('guided' if guide else 'frozen') + f'-{wave:03}')
        (guided if guide else frozen).append(sub)
        exact = [deal for deal in EXPLICIT_DEALS if deal['component'] in requests.get(deal['variant'], [])]
        use_exact = wave == 3 and bool(exact)
        request_file = sub / ('explicit-deals.json' if use_exact else 'requests.json')
        pin(request_file, exact if use_exact else requests)
        status('diagnostic_supplement', wave=wave, guided=guide, missing=len(requests))
        if not (sub / 'report.json').exists():
            args = ['--base-run', base, '--output', sub, *common]
            if use_exact:
                args += ['--deals', request_file]
            else:
                args += ['--target-variants', request_file, '--target-repeats', str(min(wave + 1, 12)),
                         '--target-seed-offset', str(wave), '--candidates', str(min(wave * 32, 256))]
            run('experiment_d_diagnostic_guided.py' if guide else 'experiment_d_diagnostic_targeted.py', *args)
