"""Read-only advantage diagnostics on retained, committed prior training games.

No gameplay, model inference, optimizer update, or remote file mutation occurs.
Only scalar behavior records and probabilities are retained in memory.
"""
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'hartford-identity-gae-ab-2026-11-03/launch.json'

REMOTE = r'''
import ast, hashlib, json, math, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from patchwork_automaton.neural.advantages import terminal_gae
from patchwork_automaton.neural.rollout_records import read_trajectory

launch = json.load(sys.stdin)
project = Path(launch['project'])
def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def read(path): return json.loads(Path(path).read_text())

# Execute the exact frozen normalization function without importing TensorFlow.
normalization_path = project / 'src/patchwork_automaton/neural/ppo.py'
tree = ast.parse(normalization_path.read_text())
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'normalized_advantages')
namespace = {'np': np}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(normalization_path), 'exec'), namespace)
normalize = namespace['normalized_advantages']

source_paths = ['src/patchwork_automaton/neural/ppo.py', 'src/patchwork_automaton/neural/advantages.py',
                'src/patchwork_automaton/neural/rollout_records.py']
pins = {}
for rel in source_paths:
    path = project / rel
    pins[str(path)] = sha(path)
    if pins[str(path)] != launch['source_hashes'][rel]:
        raise ValueError('Frozen diagnostic source changed: ' + rel)

def compare(reference, candidate, selected, basis, entropy_sq):
    x = np.asarray(reference[selected], np.float64)
    y = np.asarray(candidate[selected], np.float64)
    if not len(x): return {'choices': 0}
    correlation = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
    policy_norm = math.sqrt(float(np.sum(y*y*basis[selected])))
    entropy_norm = math.sqrt(float(np.sum(entropy_sq[selected])))
    return dict(choices=len(x), mc_std=float(x.std()), advantage_std=float(y.std()),
        mean=float(y.mean()), mean_absolute=float(np.abs(y).mean()), correlation_with_mc=correlation,
        sign_agreement_with_mc=float(np.mean(np.sign(x) == np.sign(y))),
        rms_difference_from_mc=float(np.sqrt(np.mean((x-y)**2))),
        categorical_logit_policy_gradient_l2=policy_norm,
        categorical_logit_entropy_gradient_l2=entropy_norm,
        entropy_to_policy_logit_gradient_ratio=entropy_norm/policy_norm if policy_norm else None)

result = dict(schema=1, observed_at=datetime.now(timezone.utc).isoformat(), passed=False,
    method=dict(rounds=[49,50], partition='training only', intermediate_rewards=0,
        terminal_bootstrap=0, gamma=1, lambdas=[0.95,0.99,1.0],
        normalization='Exact frozen normalized_advantages, independently per round on training choices; floor=1',
        distance='Recorded learner decisions until terminal decision, including forced actions',
        gradients='Analytical loss gradients with respect to independent categorical logits at behavior policy; not network-parameter gradients',
        entropy_weight=0.01, gameplay=0, model_inference=0, optimizer_updates=0, remote_writes=0),
    limitations=['Last two retained rounds only, not all training rounds.',
        'Each arm has its own generated trajectories; this is not a paired performance comparison.',
        'Logit-space gradient balance omits the neural-network Jacobian and Adam; it does not imply parameter step sizes.',
        'Advantage agreement is diagnostic, not evidence of policy strength.'], arms={})

for arm in ('control', 'gae'):
    root = Path(launch['arms'][arm]['output'])
    report_path = root / 'report.json'; report = read(report_path)
    if report['status'] != 'complete' or report['completed_games'] != 50000:
        raise ValueError('Prior arm is not complete')
    pins[str(report_path)] = sha(report_path)
    aggregate = {key: [] for key in ['mc','gae095','gae099','gae100','choices','distance','basis','entropy_sq']}
    rounds = []; lengths = []; games = 0; trajectories = 0
    for number in (49,50):
        row = report['rounds'][number-1]
        state_path = root / 'checkpoints' / f'round-{number:04d}' / 'state.json'
        if sha(state_path) != report['checkpoints'][str(number)]['state.json']:
            raise ValueError('Checkpoint state pin mismatch')
        pins[str(state_path)] = sha(state_path)
        if read(state_path)['round_result'] != row:
            raise ValueError('Committed round differs from report')
        games_path = Path(row['games_file'])
        if sha(games_path) != row['games_sha256']:
            raise ValueError('Committed games pin mismatch')
        pins[str(games_path)] = row['games_sha256']
        train = [g for g in read(games_path) if g['partition'] == 'training']
        if len(train) != 800: raise ValueError('Wrong retained training partition')
        raw = {key: [] for key in ['mc','gae095','gae099','gae100','choices','distance','basis','entropy_sq']}
        for game in train:
            games += 1
            for trajectory in game['trajectories']:
                path = Path(trajectory['path'])
                if sha(path) != trajectory['sha256']:
                    raise ValueError('Trajectory pin mismatch: ' + str(path))
                pins[str(path)] = trajectory['sha256']
                values=[]; choices=[]; basis=[]; entropy_sq=[]
                for sample in read_trajectory(path):
                    p = np.exp(np.asarray(sample.log_probs, np.float64))
                    logp = np.asarray(sample.log_probs, np.float64)
                    if not np.isfinite(p).all() or not np.isfinite(sample.value) or not np.isclose(p.sum(),1,atol=1e-5):
                        raise ValueError('Nonfinite or malformed behavior')
                    if not sample.arrays['candidate_mask'].all() or len(p) != len(sample.arrays['candidate_mask']):
                        raise ValueError('Unexpected candidate masking')
                    residual = p.copy(); residual[sample.action] -= 1
                    entropy = -np.sum(p*logp)
                    values.append(sample.value); choices.append(len(p)>1)
                    basis.append(float(np.dot(residual,residual)))
                    entropy_sq.append(float(np.sum((0.01*p*(logp+entropy))**2)))
                count = len(values)
                if count != trajectory['samples']: raise ValueError('Incomplete trajectory')
                trajectories += 1; lengths.append(count)
                values=np.asarray(values,np.float32)
                mc=np.asarray(trajectory['reward']-values,np.float32)
                g100=terminal_gae(values,trajectory['reward'],lam=1.0)
                if not np.array_equal(mc,g100): raise ValueError('Lambda1 differs from MC')
                for key,val in [('mc',mc),('gae095',terminal_gae(values,trajectory['reward'],lam=.95)),
                                ('gae099',terminal_gae(values,trajectory['reward'],lam=.99)),('gae100',g100),
                                ('choices',choices),('distance',np.arange(count-1,-1,-1)),
                                ('basis',basis),('entropy_sq',entropy_sq)]: raw[key].extend(val)
        choices=np.asarray(raw['choices'],bool)
        local={key:np.asarray(val) for key,val in raw.items()}
        for key in ('mc','gae095','gae099','gae100'):
            local[key]=normalize(raw[key],np.zeros(len(choices),np.float32),choices,1.0)
        if not np.array_equal(local['mc'],local['gae100']): raise ValueError('Normalized lambda1 mismatch')
        rounds.append(dict(round=number,training_games=800,recorded_samples=len(choices),
            choices=int(choices.sum()), metrics={key:compare(local['mc'],local[key],choices,
                local['basis'],local['entropy_sq']) for key in ('mc','gae095','gae099','gae100')}))
        for key,val in local.items(): aggregate[key].append(val)
    joined={key:np.concatenate(val) for key,val in aggregate.items()}
    selections={'all':joined['choices']}
    for label,low,high in [('0-19',0,20),('20-49',20,50),('50-99',50,100),('100+',100,100000)]:
        selections[label]=joined['choices']&(joined['distance']>=low)&(joined['distance']<high)
    result['arms'][arm]=dict(training_games=games,trajectories=trajectories,recorded_samples=len(joined['mc']),
        length_quantiles={str(q):float(np.percentile(lengths,q)) for q in (0,25,50,75,90,95,100)},
        rounds=rounds,by_distance={label:{key:compare(joined['mc'],joined[key],mask,joined['basis'],joined['entropy_sq'])
            for key in ('mc','gae095','gae099','gae100')} for label,mask in selections.items()})
for path,digest in pins.items():
    if sha(path)!=digest: raise ValueError('Read artifact changed during diagnostic: '+path)
result.update(passed=True,lambda1_exact_mc=True,artifact_hashes_before_and_after=pins,
    artifacts_verified=len(pins),terminal_coefficient_after_75={str(x):x**75 for x in (.95,.99,1.)})
print(json.dumps(result,allow_nan=False))
'''


def main():
    launch = json.loads(PREVIOUS.read_text())
    environment = dict(launch['environment'], CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1')
    command = shlex.join(['env', *[f'{k}={v}' for k,v in environment.items()],
        launch['remote']['venv_python'], '-c', REMOTE])
    output = HERE / 'advantage-diagnostic.json'
    if output.exists():
        raise FileExistsError('Preserve the existing diagnostic; do not overwrite it')
    run = subprocess.run(launch['remote']['ssh_argv_prefix'] + [command],
        input=json.dumps(launch), capture_output=True, text=True, timeout=600)
    (HERE / 'advantage-diagnostic-stderr.log').write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(run.stderr)
    diagnostic = json.loads(run.stdout)
    output.write_text(json.dumps(diagnostic, indent=2) + '\n')
    print(json.dumps({k:diagnostic[k] for k in ('passed','artifacts_verified','lambda1_exact_mc')}))
    for name, arm in diagnostic['arms'].items():
        print(name, json.dumps(arm['by_distance']['all']))


if __name__ == '__main__':
    main()
