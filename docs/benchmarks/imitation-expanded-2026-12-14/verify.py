"""Verify the published aggregates against the recorded digests, without raw captures."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sums(name):
    return {line.split(maxsplit=1)[1]: line.split()[0] for line in (ROOT / name).read_text().splitlines()}


def verify(check_source=False):
    export = read('export.json')
    plan = read('training-protocol.json')
    repack = read('repack-audit.json')
    audit = read('audit/evidence/full-corpus-audit.json')
    training = read('seeds/42/result.json')
    protocol = read('head-to-head/protocol.json')
    old = read('previous-150k.json')
    new = read('head-to-head/summary.json')
    paired = read('head-to-head/paired-check.json')['all_scheduled']
    report = read('head-to-head/verification.json')
    frozen = sums('archived.sha256')
    expected = sums('final.sha256')
    if check_source:
        for path, sha in expected.items():
            if path.startswith('scripts/'):
                assert digest(REPO / path) == sha, path
        for path, sha in read('v6-sources.json').items():
            if '/neural/' in path:
                assert digest(REPO / path) == sha, path
    assert export['rustmage_revision'] == 'ed9af172673b102f36d5bfaa252f8714fd540354'
    assert expected['v6.patch'] == digest(ROOT / 'v6.patch') == plan['feature_patch_sha256']
    assert expected['rustmage-card-traits.json'] == plan['traits_sha256']
    assert repack['success'] and audit['success'] and repack['learned_vocabulary_unchanged']
    assert repack['dataset_sha256'] == audit['dataset_sha256'] == plan['dataset_sha256']
    assert repack['coverage']['captures'] == 150047
    assert plan['repack_audit_sha256'] == digest(ROOT / 'repack-audit.json')
    assert training['protocol'] == read('seeds/42/protocol.json')
    assert training['critic_unchanged'] and len(training['epochs']) == 10
    best = min(training['epochs'], key=lambda e: e['validation']['cross_entropy'])
    assert best['epoch'] == training['best_epoch'] == 10
    assert best['validation']['cross_entropy'] == training['best_validation_cross_entropy']
    assert training['best_checkpoint_sha256'] == new['candidate_sha256'] == frozen['seeds/42/best.keras']
    assert old['baseline_sha256'] == new['baseline_sha256'] == plan['baseline_sha256']
    assert report['verified_games'] == 10000 and report['verified_deals'] == 2500
    assert report['equal_exposure'] and report['saved_game_file_sha256'] == frozen['head-to-head/games.jsonl.gz']
    assert report['summary_sha256'] == digest(ROOT / 'head-to-head/summary.json')
    assert new['protocol_sha256'] == digest(ROOT / 'head-to-head/protocol.json')
    assert new['schedule_sha256'] == protocol['schedule_sha256']
    assert protocol['sampling'] == 'sampled' and protocol['temperature'] == .5
    for row, label in ((old, 'previous'), (new, 'refreshed')):
        n = row['new_wins'] + row['old_wins'] + row['incomplete'] + row['natural_draws']
        score = (row['new_wins'] + .5 * (row['natural_draws'] + row['incomplete'])) / n
        assert n == row['games'] == 10000 and row['deals'] == 2500
        assert isclose(score, row['all_scheduled_score']) and isclose(score, paired[label])
    assert isclose(paired['refreshed'] - paired['previous'], paired['change'])
    print('Verified RustMage source revision, feature patch, split, selected epoch and both 10,000-game scores.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-source', action='store_true',
                        help='Compare the current exporter and neural modules with the run snapshot')
    verify(parser.parse_args().check_source)
