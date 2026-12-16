"""Independently reconcile the shared study's aggregate reports and portable bundle."""

from hashlib import sha256
import csv
import json
from math import isclose
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parents[3] / 'models' / ROOT.name
ARCHIVE = MODEL / 'joint-belief.tar.gz'


def packaged_files():
    """Read the frozen checkpoint and source directly, without extracting any paths."""
    expected = (MODEL / (ARCHIVE.name + '.sha256')).read_text().split()[0]
    assert sha256(ARCHIVE.read_bytes()).hexdigest() == expected
    contents = {}
    with tarfile.open(ARCHIVE) as tar:
        for member in tar:
            assert member.name.startswith('joint-belief/') and member.isfile()
            name = member.name.split('/', 1)[1]
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert name not in contents
            if name.endswith(('.npz', '.npy')):
                assert name in {'fit/best.npz', 'fit/space.npz', 'lists/bank.npz', 'traits.npy'}
            contents[name] = tar.extractfile(member).read()
    manifest = contents.pop('SHA256SUMS').decode().splitlines()
    assert {line[66:]: line[:64] for line in manifest} == {
        name: sha256(data).hexdigest() for name, data in contents.items()
    }
    for name, data in contents.items():
        if (ROOT / name).is_file():
            assert data == (ROOT / name).read_bytes(), name
    return contents


BUNDLE = packaged_files()


def read(name):
    return BUNDLE[name] if name in BUNDLE else (ROOT / name).read_bytes()


def value(name):
    return json.loads(read(name))


def table(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def check(a, b):
    if not isclose(float(a), float(b), abs_tol=2.0e-9, rel_tol=1.0e-8):
        raise ValueError(f'Mismatched aggregate {a} and {b}')


def digest(name):
    return sha256(read(name)).hexdigest()


def panels(name, metric):
    report = table(name + '/scores.csv')
    whole = {r['arm']: r for r in report if r['group'] == r['turn'] == 'all'}
    if len(whole) != len({r['arm'] for r in report}):
        raise ValueError('Missing overall row')
    scores = {(r['group'], r['turn'], r['arm']): r for r in report}
    if len(scores) != len(report):
        raise ValueError('Duplicate score rows')
    for arm, r in whole.items():
        parts = [
            a for a in report if a['group'] == 'all' and a['turn'] != 'all' and a['arm'] == arm
        ]
        n = sum(int(a.get('scored', a['n'])) for a in parts)
        check(n, r.get('scored', r['n']))
        for k in (metric, 'count_score', 'exact'):
            if r.get(k):
                check(sum(int(a.get('scored', a['n'])) * float(a[k]) for a in parts) / n, r[k])
    pairs = table(name + '/paired.csv')
    for r in pairs:
        if r['group'] != 'all' or r['turn'] != 'all' or r['metric'] == 'novel_recall':
            continue
        a, b = whole[r['arm']], whole[r['reference']]
        if a.get('scored', a['n']) != b.get('scored', b['n']):
            continue
        check(float(a[r['metric']]) - float(b[r['metric']]), r['delta'])
        if r['low']:
            check(0.5 * (float(r['low']) + float(r['high'])), r['delta'])
    return whole


def validate():
    record = value('fit/protocol.json')
    final = value('fit/result.json')
    epochs = value('fit/epochs.json')
    best = value('fit/best.json')
    assert record['options']['seed'] == 42 and not record['options']['smoke']
    assert record['training_positions'] == final['covered'] == 2374465
    assert record['training_games'] == 153454 and record['validation_games'] == 19404
    assert best['epoch'] == min(epochs, key=lambda r: r['score'])['epoch'] == final['epoch']
    assert len(epochs) == final['epochs']
    check(final['reloaded'], final['validation'])
    for k, v in record['sources'].items():
        assert digest('src/patchwork_automaton/belief/' + k) == v
    assert best['protocol'] == digest('fit/protocol.json')
    assert best['weights'] == digest('fit/best.npz') == final['weights']
    assert digest('traits.npy') == value('vocab.json')['traits_sha256']
    assert digest('vocab.json') == record['vocab']
    assert digest('lists/bank.npz') == value('lists/bank.json')['sha256']
    assert digest('fit/space.npz') == value('fit/space.json')['sha256']
    law = value('calibration.json')
    assert (
        law['split'] == 1
        and law['positions'] == 8192
        and law['end_steps'] == 68882
        and not law['smoke']
    )
    assert law['signature']['network'] == best['weights']
    for name in ('hands', 'decks', 'objects'):
        result = value(name + '/receipt.json')
        assert result['signature'] == law['signature']
        assert result['calibration'] == digest('calibration.json')
        assert result['source'] == digest('src/patchwork_automaton/belief/shared/' + name + '.py')
    ref = value('reference/verified.json')
    hand = value('hands/receipt.json')
    assert hand['frames'] == ref['frames']
    assert hand['matches'] == hand['positions'] == 12000 and hand['verified_uniform']
    assert hand['joint_worlds'] == hand['positions'] * hand['draws']
    scores = panels('hands', 'matched')
    for k, v in ref['scores'].items():
        check(scores['separate'][k], v)
    decks = panels('decks', 'recovered')
    assert int(decks['joint_match']['n']) == 68976
    assert value('decks/receipt.json')['supported'] == 68209
    special = value('objects/receipt.json')
    assert special['slots'] == 1213 + 1127
    assert value('sensitivity.json')['hands'] == digest('hands/receipt.json')
    assert value('sensitivity.json')['decks'] == digest('decks/receipt.json')
    audit = value('audit.json')
    assert audit['signature'] == law['signature'] and max(audit['max_deltas'].values()) <= 1.0e-4
    assert audit['checked'] == sum(audit['worlds'].values())
    assert audit['matched_draws']['worlds'] == audit['worlds']['ordinary']
    print(
        'Verified split, coverage, checkpoint, calibration, paired comparisons, temporal totals, world audit and archive.'
    )


if __name__ == '__main__':
    validate()
