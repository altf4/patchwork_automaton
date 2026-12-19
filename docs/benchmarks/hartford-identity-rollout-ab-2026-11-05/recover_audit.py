"""Stage and launch the validated audit-only continuation on Raytracer."""
import argparse
import json
from pathlib import Path

from audit_training import read
from manage import remote_python
from monitor import store


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'audit-reason-recovery-v1'


def run(action):
    path = HERE / 'launch.json'
    launch = read(path)
    payload = dict(action=action, launch=launch)
    if action == 'prepare':
        if launch != read(EVIDENCE / 'launch-before.json'):
            raise ValueError('The original failure launch must still be selected for preparation')
        payload.update(audit_source=(HERE / 'audit_training.py').read_text(),
                       expected_adjudications=dict(wall_clock_timeout=1822, turn_limit=3))
    response = remote_python(launch['remote'], (EVIDENCE / 'recover_remote.py').read_text(), payload, 600)
    (EVIDENCE / f'{action}-stdout.log').write_text(response.stdout)
    (EVIDENCE / f'{action}-stderr.log').write_text(response.stderr)
    if response.returncode:
        raise RuntimeError(response.stderr)
    result = json.loads(response.stdout)
    if action == 'prepare':
        store(EVIDENCE / 'amendment.json', result['amendment'])
        store(EVIDENCE / 'control-audit.json', result['audit'])
        store(path, result['launch'])
        return result['amendment']
    store(EVIDENCE / 'start-receipt.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'start'))
    print(json.dumps(run(parser.parse_args().action), indent=2))
