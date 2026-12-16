"""Verify run receipts and aggregate arithmetic without the private replay corpus."""
import csv
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent
R = P / 'results'
J = P.parent / 'belief-shared-20261216'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name):
    with (R / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def close(a,b,tol=1.e-10):
    assert abs(float(a)-float(b)) < tol, (a,b)


def main():
    reports = {file.stem: json.loads(file.read_text()) for file in R.glob('*.json')}
    for key, value in reports.items():
        code = value['code']
        if isinstance(code,str):
            name = {'inspection':'inspect_draws'}.get(key,key)
            code = {name + '.py': code}
        for src, fingerprint in code.items():
            assert fingerprint == sha(P / src), src
        for ref in ('controls','choices','score','summary','ambiguity'):
            if ref in value and ref!=key:
                assert value[ref] == sha(R / (ref+'.json')), (key,ref)
        if 'csv' in value:
            rows = value['csv']
            if isinstance(rows,str):
                rows = {('family_confidence' if key=='family_audit' else key)+'.csv':rows}
            for name, digest in rows.items():
                assert digest == sha(R / name), name
    controls = reports['controls']
    assert controls['protocol']==sha(P/'protocol.md')
    assert controls['previous']==sha(J/'hands/receipt.json')
    assert controls['signature']==json.loads((J/'hands/receipt.json').read_text())['signature']
    assert reports['choices']['scored']==reports['family_audit']['verified_distances']
    assert controls['verified_deck_draws']==reports['choices']['old_choices_reproduced']==768000
    assert reports['score']['primary_worlds']==5*controls['verified_deck_draws']
    assert reports['inspection']['brier_reconstructed']
    for s in reports['score']['identical_input_checks'].values():
        assert max(s['max_errors'].values()) == 0.
    rows = {(r['group'],r['arm']):r for r in table('scores')}
    coverage = {r['group']:r for r in table('coverage')}
    assert len(rows)==reports['summary']['groups']*len(reports['score']['arms'])
    with (J/'hands/scores.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['group']!='all' or r['turn']!='all' or r['arm'] not in ('joint','given_joint'):
                continue
            name = 'current' if r['arm']=='joint' else 'true'
            for key in controls['verified_per_position']:
                close(r[key],rows['all',name][key])
    for item in table('paired'):
        g,k = item['group'],item['metric']
        close(float(rows[g,item['arm']][k])-float(rows[g,item['reference']][k]),item['delta'])
        for direction,sign in [('low',-1),('high',1)]:
            close(item[direction],float(item['delta'])+sign*1.959964*float(item['se']))
    for (group,arm),s in rows.items():
        close(float(s['count_score']),2.-2.*float(s['matched'])-float(s['diversity']))
        if arm in ('nearest_short','nearest_all'):
            base = 'current' if arm=='nearest_short' else 'direct'
            close(float(s['exact_list'])*int(s['n']),coverage[group][base+'_exact_present'])
            close(float(s['within4'])*int(s['n']),coverage[group][base+'_within4_present'])
        if group!='all':
            continue
        for parts in (['ever_none','ever_lands','ever_nonland'], ['known','new'],
                      ['exact_short','exact_omitted','new'], ['compressed','uncompressed'],
                      ['first','later']):
            assert sum(int(rows[g,arm]['n']) for g in parts)==12000
            for key in ['matched','count_score','support','inventory','exact_list']:
                close(sum(float(rows[g,arm][key])*int(rows[g,arm]['n']) for g in parts)/12000,s[key])
    family = table('families')
    for g,arm in {(a['group'],a['arm']) for a in family}:
        selected = [a for a in family if (a['group'],a['arm'])==(g,arm)]
        close(sum(float(a['probability']) for a in selected),1.)
        for key,metric in [(arm,'matched'),('true','supplied')]:
            close(sum(float(a[metric])*float(a['probability']) for a in selected),rows[g,key]['matched'])
        close(sum(float(a['share_of_gap']) for a in selected),1.)
    for a in table('family_confidence'):
        if a['bin']=='all':
            close(a['observed_mass'],rows[a['group'],a['arm']]['tag_mass'])
    print('All hashes, frozen references, paired intervals, subgroup totals, family checks and inventory counts agree.')


if __name__=='__main__':
    main()
