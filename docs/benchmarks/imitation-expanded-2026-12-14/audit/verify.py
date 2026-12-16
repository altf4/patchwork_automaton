"""Verify the refreshed pack against the last, already certified menu-corrected pack.

From feature-refresh on raytracer, source env.sh train, then run
    python -u audit/verify.py --pilot
    python -u audit/verify.py
Pilot checks have a separate output directory. Only the full audit may invoke the
release certifier. It requires independent conversion, overfit, reload and live
playback receipts bound to THIS encoder. No training or repacking is performed.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import orjson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT.parent
OLD = RUN / 'full'
CORPUS = RUN.parent
TRAIN = ROOT / 'train-v6-0c06d51ec2'
SOURCE = RUN / 'offer-source'
NATIVE = ROOT / 'input/native'
CONTEXT = CORPUS / 'choice-context.jsonl.gz'
CERTIFIER = CORPUS / 'release/project/scripts/certify-staged-training.py'
OLD_PACK = OLD / 'staged-corrected'
CONVERTER = '279fedc9f4365bf5942c252c8b93fc2f4dcf4782f81d24a24c7475c8ee54ce4f'
CONFIG = 'ac9b338f7db9576f11283f6c7eb60bb7b376e6a2618754e6e7495b8b5008269c'
TRAIT_FILE = 'd1afeb3931d07f247231ca2a035a99c0119c8908f003c94393b25a86a1b8c5b1'
FINGERPRINT = 'e045ce35ae41651784e1b104fdcdafd42b880d94a6d204e9a804f5a3edf464de'
PRINT_MAP = 'ff72c645747b199fa147d5f3b7288f84ff703de0585a78dc5cd1222fecc8db73'
REFERENCE = 'e2fd8aab3fec56a6828cc6c0002ba0c33846be835c544b6d50d02df3c70333a6'
REVISION = 'ed9af172673b102f36d5bfaa252f8714fd540354'
START = time.monotonic()
PARTS = ('training','validation')


def log(*values):
    print(f'[{time.monotonic()-START:.1f}s]', *values, flush=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    path = Path(path)
    raw = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    return orjson.loads(raw)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, sort_keys=True,indent=2,allow_nan=False) + '\n')
    temp.replace(path)


def pins():
    from patchwork_automaton.replay import staged_readiness,train_hartford_native
    require(Path(staged_readiness.__file__).resolve().is_relative_to(TRAIN), 'Source env.sh train first')
    require(Path(train_hartford_native.__file__).resolve().is_relative_to(TRAIN), 'Wrong learner')
    require(Path(os.environ['PATCHWORK_CARD_TRAITS']).resolve()==ROOT/'rustmage-card-traits.json',
            'Wrong trait table selected')
    expected = {
        ROOT/'input/encoder.json': CONFIG,
        ROOT/'rustmage-card-traits.json': TRAIT_FILE,
        NATIVE/'arena-card-map.json.gz': PRINT_MAP,
        NATIVE/'dataset.json': '217d31c3a6972f17855f2f3db9670e2839c8e40d82c3e2e530e5de50b94df590',
        RUN/'audit150k/cards.csv': '13c624bbbed219b4d06649a9d4413778ae914f7ce52174ec456634c22cd14f1b',
        RUN/'input/encoder.json': '335045c622f58ae36649cced599ffc6318faae5f8e7051d0eee9ed3e6b31636a',
        OLD_PACK/'dataset.json': REFERENCE,
        OLD_PACK/'training-readiness.json': 'b2e3b60ab1d9b964b11d934f613dc445544126cde09f116c2ae177ccbfc50e3a',
        OLD/'preparation.json': '41052790749387ef93268c1e5b9a68dbedb12ad01ed465cc802269d26dd211ac',
        OLD/'recovery/evidence/full-corpus-audit.json':'40d297b3f92e7d65b23f70823aed3ed27daadff65153b871faab1f70cb494af7',
        CORPUS/'snapshot.json':'4cf107d8869912a049cfcf8b3b2d2e427e7e6f86683a6f167fe00d9ac96310e4',
        SOURCE/'target/release/patchwork-replay-converter':CONVERTER,
        Path(staged_readiness.__file__): '022ba203f99774d12474d5db9f73fbd0c8cfde5a5f146d3721659099a27f21f8',
        Path(train_hartford_native.__file__): 'fe569da7d39ccd1ec5b112f8fbc0393d98cbb9370389d2eebbe619db36998aa6',
        CERTIFIER: '58ba55619f7e6f24315142bfe9dc561f9ca80a688ba2cdd892e644fc930c6f59',
    }
    for path, digest in expected.items():
        require(sha(path) == digest, f'Unrecognized file: {path}')
    return {str(path.relative_to(CORPUS)):digest for path,digest in expected.items()}


def inputs(dataset, prior, pilot):
    from patchwork_automaton.replay.hartford_native_features import NativeEncoder
    from patchwork_automaton.replay.staged_readiness import verify_training_receipt
    previous = verify_training_receipt(OLD_PACK/'dataset.json',prior)
    prep=read(OLD/'preparation.json')
    reference_audit = read(OLD/'recovery/evidence/full-corpus-audit.json')
    require(reference_audit['success'] and previous['coverage']==reference_audit['coverage']==prep['coverage']
            and reference_audit['dataset_sha256']==prep['dataset_sha256']==REFERENCE
            and previous['evidence_sha256']['dataset_audit']==sha(OLD/'recovery/evidence/full-corpus-audit.json')
            and reference_audit['repack_audit_sha256']==sha(OLD/'repack-audit.json')
            and reference_audit['payment_check_sha256']==sha(OLD/'recovery/evidence/payment-check.json'),
            'Invalid reference audit')
    cfg=read(ROOT/'input/encoder.json')
    old=read(RUN/'input/encoder.json')
    rows=list(csv.DictReader((RUN/'audit150k/cards.csv').open()))
    table=cfg['encoder']['base']['card_traits']
    require(dataset['captures']==(512 if pilot else 150047) and prior['captures']==150047,'Wrong capture count')
    require(cfg['encoder']==dataset['encoder'] and old['encoder']==prior['encoder']
            and dataset['encoder']['fingerprint']==FINGERPRINT and table['rustmage_revision']==REVISION,
            'Wrong manifest')
    require(set(cfg)==set(old) and {k for k in cfg if cfg[k]!=old[k]}=={'encoder','aliases','traits','mana_values'}
            and cfg['encoder']['cards']==prior['encoder']['cards']
            and len(set(cfg['encoder']['cards']))==len(cfg['encoder']['cards'])==18263,'Non-feature input changed')
    encoder=NativeEncoder(cfg['encoder']['cards'])
    require(read_manifest(encoder.manifest())==cfg['encoder'],'Learner and packer use different encoders')
    require(cfg['encoder']['cards'][17976:]==read(RUN/'coverage.json')['additions'], 'Inconsistent vocabulary prefix')
    helper=read(ROOT/'input-check.json')
    require(helper['encoder_config_sha256']==CONFIG and helper['traits_sha256']==table['traits_sha256']
            and helper['encoder_fingerprint']==FINGERPRINT and helper['model_forward_pass']
            and helper['live_synthetic']['matching_traits_and_mana']
            and helper['live_synthetic']['visible_names']==len(rows)==5084 and helper['live_synthetic']['hidden_probes']>0,
            'Live encoder parity evidence missing')
    before=read(RUN/'input/native/arena-card-map.json.gz')
    after=read(NATIVE/'arena-card-map.json.gz')
    require('106637' not in before and before|{'106637':'Guidance Failure'}==after
            and '4' not in after and after['3']=='[Face-Down Card]', 'Unexpected printing map change')
    require(all(cfg['aliases'].get(n,n)==old['aliases'].get(n,n) for n in set(after.values())),
            'Replay alias redirected an existing identity')
    source=read(NATIVE/'dataset.json')
    new_card_map=source['card_map']
    require(source==read(RUN/'input/native/dataset.json')|{'card_map':new_card_map}
            and new_card_map['sha256']==PRINT_MAP, 'Source metadata changed outside map')
    ids=set(cfg['encoder']['cards'])
    for row in rows:
        name=row['name']; key=cfg['aliases'].get(name,name)
        require(all(after[gid]==name for gid in row['arena_ids'].split('|'))
                and key in cfg['mana_values'] and all(cfg['traits'][key][:3])
                and (key in ids or name=='Guidance Failure' and not int(row['training'])),
                f'Absent or unsupported {name}')
    allowed={'source_card_map_sha256','encoder','source_dataset_sha256','producer','config_sha256','bytes','seconds',
             'shards','counts','payment_expansions','matches','captures'}
    require(set(prior)==set(dataset) and not {k for k in prior if k not in allowed and prior[k]!=dataset[k]},
            'Converter contract changed outside the feature refresh')
    files=[*sorted((SOURCE/'src').glob('*.rs')),SOURCE/'Cargo.toml',SOURCE/'Cargo.lock']
    require(dataset['code']=={str(p.relative_to(SOURCE)):sha(p) for p in files},'Converter source mismatch')
    require(dataset['producer']==prior['producer']|{'encoder_config_sha256':CONFIG}
            and dataset['producer']['binary_sha256']==CONVERTER
            and dataset['source_card_map_sha256']==PRINT_MAP and dataset['chunk_captures']==64, 'Converter mismatch')
    return cfg,old,rows,helper,reference_audit


def read_manifest(obj):
    return json.loads(json.dumps(obj,ensure_ascii=False,allow_nan=False))


def check_source(dataset, prior_audit):
    """The source hashes and split hash are also checked by the archived official audit."""
    prep=read(OLD/'preparation.json')
    snapshot=read(CORPUS/'snapshot.json')
    files=CORPUS/'raw-files.txt'
    require(sha(files)==snapshot['filenames_sha256']==prep['raw_file_list_sha256']
            and prep['split_sha256']==dataset['split_sha256']
            and prep['context_sha256']==dataset['context_sha256']
            and prep['native_capture_sha256']==dataset['source_capture_ledger_sha256'],'Raw source ledger changed')
    parts=np.load(NATIVE/'capture_partitions.npy',allow_pickle=False)
    names=files.read_text().splitlines()
    require(len(names)==len(set(names))==len(parts)==150047, 'Wrong source inventory')
    digest=hashlib.sha256(); size=0; matches={}
    for i,(row,name) in enumerate(zip(map(orjson.loads,gzip.open(NATIVE/'captures.jsonl.gz')),names,strict=True)):
        require(row['index']==i and row['file']==name,'Wrong capture order')
        for m in row['match_ids']:
            require(matches.setdefault(m,int(parts[i]))==int(parts[i]),'Match crossed train/holdout boundary')
        digest.update(f"{row['sha256']}  {name}\n".encode())
        size+=row['bytes']
    require(size==snapshot['compressed_bytes'] and digest.hexdigest()==snapshot['sha256sum_lines_sha256']
            ==prior_audit['raw_sha256sum_lines_sha256'], 'Frozen sources changed')
    split=prior_audit['split']
    require({str(k):v for k,v in Counter(matches.values()).items()}==split['matches']==prep['matches']
            and split['old_training_matches_in_new_validation']==split['old_validation_matches_in_new_training']==0,
            'Different match assignment')
    return digest.hexdigest(),split


def array(path,k):
    return np.load(path/(k+'.npy'),allow_pickle=False,mmap_mode='r')


class BoardRows:
    """Reconstruct static and mana columns from the actual float32 sparse learner arrays.

    Check each distinct (learned ID, deduplicated sparse node) per shard; counts retain
    repeated observations. Include player and unknown ID slots, so a nonzero trait row
    with ID 0 must be the single known validation-only spelling.
    """
    def __init__(self,cfg,old,rows):
        self.width=width=len(cfg['unknown_traits'])
        require(width==252 and not any(cfg['unknown_traits']),'Expected 252 masked unknown columns')
        self.mv=1+width+len(cfg['zones'])+3+len(cfg['flags'])+16+6+64+6
        self.names=[None]+cfg['encoder']['cards']+['Guidance Failure']
        self.guidance=len(self.names)-1
        ids={n:i for i,n in enumerate(self.names)}
        self.observed={ids[r['name']] for r in rows}
        self.expected=np.zeros((len(self.names),width+3),dtype='f4')
        self.expected[:,0]=1.
        self.buckets={}
        self.old_status=['zero_id']*len(self.names)
        for i,n in enumerate(self.names[1:],1):
            k=cfg['aliases'].get(n,n)
            self.expected[i,1:1+width]=cfg['traits'].get(k,cfg['unknown_traits'])
            mv=cfg['mana_values'].get(k)
            if mv is not None:self.expected[i,-2:]=[math.log1p(mv)/5.,1.]
            if i not in self.observed:continue
            require(self.expected[i,1:4].all() and self.expected[i,-1]==1.,f'Unknown observed card {n}')
            before=old['traits'].get(old['aliases'].get(n,n))
            status='missing' if before is None else 'unsupported' if not before[2] else 'known'
            self.old_status[i]=status
            self.buckets.setdefault('prior_'+status,set()).add(i)
        self.buckets['named']=self.observed
        self.buckets['newly_added_ids']=set(range(17977,self.guidance))
        self.buckets['other_nonzero_ids']=set(range(1,self.guidance))-self.observed
        self.buckets['validation_only_guidance']={self.guidance}
        self.buckets['zero_id_players_or_masked']={0}
        self.counts={p:np.zeros(len(self.names),dtype=np.int64) for p in PARTS}
        self.checked=Counter()

    def shard(self,d,partition):
        ids=array(d,'identity_ids')
        base=array(d,'identity_base_nodes')
        board=array(d,'board')
        rowids=array(d,'nodes_row_ids')
        require(len(ids)==len(base) and len(board)==len(rowids) and
                0<=ids.min() and ids.max()<self.guidance and 0<=base.min() and base.max()<len(board),
                f'Invalid board identity index {d}')
        valid=np.flatnonzero(board[base])
        # Identity slots from players/objects have one board node, and all other
        # slots initially point to an empty or non-board representation.
        require(len(valid)==np.count_nonzero(board),f'Board slot count mismatch {d}')
        refs=base[valid]
        require(np.all(np.diff(refs)>0),f'Unordered logical board mapping {d}')
        splits=array(d,'nodes_splits')
        cols=array(d,'nodes_indices')
        vals=array(d,'nodes_values')
        require(len(cols)==len(vals)==splits[-1] and splits[0]==0 and np.all(np.diff(splits)>=0)
                and 0<=rowids.min() and rowids.max()<len(splits)-1,f'Invalid sparse indexing {d}')
        table=np.zeros((len(splits)-1,self.width+3),np.float32)
        keep=(cols<=self.width)|((cols>=self.mv)&(cols<=self.mv+1))
        dest=cols[keep].astype(np.int32)
        dest[dest>=self.mv]-=self.mv-(self.width+1)
        rows=np.repeat(np.arange(len(splits)-1,dtype=np.int32),np.diff(splits))[keep]
        table[rows,dest]=vals[keep]
        # Packing uses i32 node rows and fewer than 65,536 identities.
        ref_pairs=(rowids[refs].astype(np.int64)<<16)|ids[valid]
        pairs,ct=np.unique(ref_pairs,return_counts=True)
        ident=pairs&65535
        real=table[pairs>>16]
        unknown=(ident==0)&(np.any(real[:,1:]!=0,axis=1))
        if np.any(unknown):
            # Only the new printing mapping lacks a learned ID. Confirm both
            # partition and source recording before accepting that exception.
            require(partition=='validation',f'Training row with traits but no ID {d}')
            hits=np.isin(ref_pairs,pairs[unknown])
            sample=np.searchsorted(array(d,'identity_splits'),valid[hits],side='right')-1
            require(np.all(array(d,'capture')[sample]==62920),f'Unexpected zero-ID card outside Guidance Failure {d}')
            ident[unknown]=self.guidance
        expected=self.expected[ident]
        same=np.all(real[:,:-2]==expected[:,:-2],axis=1)
        same&=np.all(np.isclose(real[:,-2:],expected[:,-2:],rtol=1e-6,atol=1e-7),axis=1)
        if not same.all():
            j=np.flatnonzero(~same)[0]
            bad=np.flatnonzero(real[j]!=expected[j])
            raise ValueError(f'Static traits or mana mismatch in {d} for {self.names[ident[j]]!r} '
                             f'at sparse row {pairs[j]>>16}, columns {bad[:16]}')
        np.add.at(self.counts[partition],ident,ct)
        self.checked[partition]+=len(ct)

    def report(self,path):
        combined=self.counts['training']+self.counts['validation']
        out=dict(width=self.width,mana_column=self.mv,distinct_id_row_pairs_by_shard=dict(self.checked),
                 method='Each board slot in both partitions. Sparse rows compared exactly for all 252 static columns, plus normalized mana and presence flag. Frequencies count repeated observations, not unique decisions or games. Unnamed player slots are excluded from named-card totals.')
        groups={}
        for name,indices in self.buckets.items():
            i=list(indices)
            groups[name]=dict(names_checked=int(np.count_nonzero(combined[i])),
                              observations={p:int(c[i].sum())for p,c in self.counts.items()})
        out['groups']=groups
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['name','learned_id','prior_static_table','active_static_and_mana_match','training_observations','validation_observations'])
            for i in sorted(self.observed,key=lambda x:self.names[x]):
                writer.writerow([self.names[i],i if i!=self.guidance else 0,self.old_status[i],
                                 'yes' if combined[i] else 'no_board_observation',
                                 int(self.counts['training'][i]),int(self.counts['validation'][i])])
        out['card_counts_sha256']=sha(path)
        return out


# Arrays defining recorded targets and per-candidate semantics. The packed
# node and role offsets can legitimately change when two static rows formerly
# shared by unrelated cards cease to deduplicate to a single feature row.
IDENTICAL = set('capture response atomic action action_splits positive sample_weight kind family deck '
                'source_ability_group source_ability_unique identity_ids identity_splits identity_context identity_roles'.split())


def local_actions(path):
    ids=array(path,'local_row_ids')
    return array(path,'local_indices')[array(path,'local_splits')[ids]]


def action_identity(path):
    ids=array(path,'identity_ids')
    return ids[array(path,'identity_roles')],ids[array(path,'identity_context')]


def check_chunk(root,chunk_id,old_by_path,board,delta,shard_paths,seen_matches):
    rel=Path(f'chunks/{chunk_id:05d}')
    rcpt=read(root/rel/'receipt.json')
    ref=read(OLD_PACK/rel/'receipt.json')
    require(rcpt['counts']==ref['counts'] and rcpt['expansions_sha256']==ref['expansions_sha256']
            and rcpt['ledger_sha256']==ref['ledger_sha256'],f'Coverage or payment ledger changed in {rel}')
    require([s['path'] for s in rcpt['shards']]==[s['path'] for s in ref['shards']],
            f'Shard boundaries changed in {rel}')
    for shard in rcpt['shards']:
        key=shard['path']
        part=shard['partition']
        prev=old_by_path[key]
        require(all(shard[k]==prev[k] for k in ('partition','samples','candidates','weight','match_ids'))
                and set(shard['files'])==set(prev['files']),f'Shard metadata changed {key}')
        require(key not in shard_paths,f'Duplicate shard {key}')
        shard_paths.add(key)
        seen_matches[part].update(shard['match_ids'])
        changed={k[:-4] for k,v in shard['files'].items() if v!=prev['files'][k]}
        delta.update(changed)
        bad=changed&IDENTICAL
        d=root/key
        if bad:
            # A previously unrecognized visible object can add zero slots in this
            # one validation capture. All action IDs must still resolve identically.
            require(part=='validation' and chunk_id==983 and
                    bad<={'identity_ids','identity_splits','identity_context','identity_roles'},
                    f'Changed labels, weights, menus or IDs: {key}, {bad}')
            before=OLD_PACK/key
            for k in ('identity_ids','identity_splits','identity_context','identity_roles'):
                require(sha(before/(k+'.npy'))==prev['files'][k+'.npy']['sha256'],f'Reference changed: {key}')
            for actual,original in zip(action_identity(d),action_identity(before)):
                require(np.array_equal(actual,original),f'Changed action identity {key}')
            def nonzero(path):
                x=array(path,'identity_ids')
                y=array(path,'identity_splits')
                return x[x!=0],np.add.reduceat((x!=0).astype('i4'),y[:-1])
            require(all(np.array_equal(a,b)for a,b in zip(nonzero(d),nonzero(before))),f'Changed known identity {key}')
        if any(k.startswith('local_') for k in changed):
            before=OLD_PACK/key
            for k in ('local_indices','local_splits','local_row_ids'):
                require(sha(before/(k+'.npy'))==prev['files'][k+'.npy']['sha256'],f'Reference changed: {key}')
            require(np.array_equal(local_actions(d),local_actions(before)),f'Changed menu ordering {key}')
        board.shard(d,part)
    return rcpt['counts']


def check_conversion_evidence(dataset, root, pilot):
    parity=read(HERE/'evidence/converter-parity.json')
    require(parity['success'] and parity['parity']['success'] and parity['resume_verified']
            and parity['deterministic_across_workers']==[1,4] and parity['source_sha256']==dataset['code']
            and parity['encoder_config_sha256']==CONFIG and parity['binary_sha256']==CONVERTER
            and parity['parity']['feature_fingerprint']==FINGERPRINT,'Unbound converter parity evidence')
    if pilot:
        return None
    old_witness=read(OLD/'preparation.json')['corrected_witness']
    chunk=old_witness['capture']//dataset['chunk_captures']
    with gzip.open(root/f'chunks/{chunk:05d}/coverage.jsonl.gz','rb') as records:
        witness=next(row for row in map(orjson.loads,records)
                     if row['capture']==old_witness['capture'] and row['response']==old_witness['response'])
    require(witness==old_witness and witness==parity['high_damage_witness']|{'capture':witness['capture']},
            'Wide damage projection changed')
    return witness


def main(pilot):
    from patchwork_automaton.replay.staged_readiness import audit_dataset, verify_training_receipt
    root=ROOT/('pilot-'+CONFIG[:10] if pilot else 'staged-corrected')
    # In prefix mode all new material belongs only to the scratch audit location.
    output=HERE/'pilot-check' if pilot else ROOT
    output.mkdir(exist_ok=True)
    evidence=HERE/'evidence'
    dataset_path=root/'dataset.json'
    pinned=pins()
    digest=sha(dataset_path)
    data=read(dataset_path)
    prior=read(OLD_PACK/'dataset.json')
    cfg,old,rows,probes,prior_audit=inputs(data,prior,pilot)
    config_hash=hashlib.sha256(orjson.dumps(read(root/'config.json'),option=orjson.OPT_SORT_KEYS)).hexdigest()
    require(config_hash==data['config_sha256'],'Staged config hash mismatch')
    witness=check_conversion_evidence(data,root,pilot)
    ledger_digest,split=check_source(data,prior_audit)
    log('Verified frozen converter, source ledgers, original match splits, learned IDs, trait table, and parity.')
    old_shards={r['path']:r for r in prior['shards']}
    n_chunks=math.ceil(data['captures']/data['chunk_captures'])
    require(data['payment_expansions']==prior['payment_expansions'][:n_chunks],
            'Payment expansion order or content changed')
    if not pilot:
        require(data['matches']==prior['matches'] and data['counts']==prior['counts'],'Coverage differs from prior pack')
    counts=Counter()
    seen={p:set()for p in PARTS}
    changes=Counter()
    checked=set()
    board=BoardRows(cfg,old,rows)
    for i in range(n_chunks):
        counts.update(check_chunk(root,i,old_shards,board,changes,checked,seen))
        if i%100==99 or i+1==n_chunks:
            log('Verified labels and sparse board inputs',i+1,'/',n_chunks)
    require(counts==data['counts'] and checked=={s['path']for s in data['shards']},'Conservation audit incomplete')
    require(len(checked)==len(data['shards']) and (pilot or checked==set(old_shards)),
            'Shard inventory differs')
    require(not seen['training']&seen['validation'] and {p:len(v)for p,v in seen.items()}==data['matches'],
            'Match assignment differs')
    require(data['bytes']==sum(s['bytes']for s in data['shards'])
            ==sum(f['bytes']for s in data['shards']for f in s['files'].values()),'Packed byte accounting mismatch')
    card_table=output/'board-feature-check.csv'
    features=board.report(card_table)
    groups=features['groups']
    ref=probes['packed_sample']
    for category in ('prior_missing','prior_unsupported','newly_added_ids'):
        require(all(groups[category]['observations'][p]>0 for p in PARTS),
                f'No exercised examples for {category}')
    require(groups['named']['names_checked']>=ref['unique_names_checked'] and
            groups['newly_added_ids']['names_checked']>=ref['new_names_checked'],'Pilot did not carry over')
    if pilot:
        require(sum(groups['named']['observations'].values())==ref['checked_board_observations']
                and groups['newly_added_ids']['observations']==ref['new_card_observations'],'Pilot disagreement')
    log('Verified named board observations',groups['named'])
    log('Running official source, shard hash, ledger, sparse array and response weight audit')
    coverage=audit_dataset(dataset_path,NATIVE,CONTEXT,allow_prefix=pilot)
    require(sha(dataset_path)==digest,'Manifest changed while being checked')
    if pilot:
        require({p:coverage[p]for p in PARTS}==ref['decisions'] and coverage['captures']==512,'Wrong pilot')
    else:
        require(coverage==prior_audit['coverage'],'Full learner counts differ from certified reference')
    report=dict(success=True,scope='pilot' if pilot else 'full',dataset_sha256=digest,
                prior_dataset_sha256=REFERENCE,encoder_config_sha256=CONFIG,encoder_fingerprint=FINGERPRINT,
                source_card_map_sha256=PRINT_MAP,traits_file_sha256=TRAIT_FILE,
                traits_sha256=cfg['encoder']['base']['card_traits']['traits_sha256'],rustmage_revision=REVISION,
                learned_vocabulary_unchanged=True,learned_ids=len(cfg['encoder']['cards']),
                added_public_printing={'106637':'Guidance Failure'},coverage=coverage,unsafe_id_reassignments=0,
                match_overlap=len(seen['training']&seen['validation']),matches=data['matches'],
                checked_new_bytes=data['bytes'],checked_shards=len(checked),checked_chunks=n_chunks,
                source_provenance_sha256=pinned,
                checked_old_shard_manifest_sha256=REFERENCE,
                array_changes_by_shard_count=dict(changes),
                unchanged_arrays=sorted(IDENTICAL-set(changes)),
                unchanged_coverage_ledgers=True,unchanged_payment_expansions=True,
                unchanged_targets_and_response_weights=True,unchanged_candidate_kinds_and_order=True,
                board_feature_validation=features,verifier_sha256=sha(__file__),
                live_and_pilot_evidence_sha256=sha(ROOT/'input-check.json'),
                conversion_evidence_sha256=sha(evidence/'converter-parity.json'))
    comparison=output/'repack-audit.json'
    save(comparison,report)
    log('Verified conservation, current features and active model inputs:',coverage)
    if pilot:
        log('Pilot audit only. No full training receipt issued.')
        return
    audit=evidence/'full-corpus-audit.json'
    save(audit,dict(success=True,output=str(root),dataset_sha256=digest,counts=data['counts'],
                    coverage=coverage,split=split,full_witness=witness,raw_sha256sum_lines_sha256=ledger_digest,
                    prior_certification_sha256=sha(OLD_PACK/'training-readiness.json'),
                    repack_audit_sha256=sha(comparison),board_feature_counts_sha256=sha(card_table),
                    traits_file_sha256=TRAIT_FILE,verifier_sha256=sha(__file__)))
    paths={'converter_parity':'converter-parity.json','learner_smoke':'learner-smoke.json',
           'pr687_playback':'pr687-playback.json','runtime_pin':'runtime-pin.json','dataset_audit':audit.name}
    expected_evidence={k:sha(evidence/path)for k,path in paths.items()}
    require(expected_evidence['converter_parity']==report['conversion_evidence_sha256'],
            'Conversion evidence changed during verification')
    subprocess.run([sys.executable,CERTIFIER,dataset_path,NATIVE,CONTEXT,
                    '--conversion-check',evidence/paths['converter_parity'],
                    '--overfit-check',evidence/paths['learner_smoke'],
                    '--playback-check',evidence/paths['pr687_playback'],
                    '--runtime-pin',evidence/paths['runtime_pin'],'--dataset-audit',audit],check=True)
    receipt=verify_training_receipt(dataset_path,data)
    require(receipt['evidence_sha256']==expected_evidence and receipt['coverage']==coverage,
            'Readiness receipt was not bound to the expected refreshed evidence')
    save(ROOT/'preparation.json',dict(dataset=str(dataset_path),dataset_sha256=digest,coverage=coverage,
         **split,staged_matches=data['matches'],source_sha256=data['code'],converter_sha256=CONVERTER,
         corrected_witness=witness,raw_file_list_sha256=sha(CORPUS/'raw-files.txt'),
         native_capture_sha256=data['source_capture_ledger_sha256'],context_sha256=data['context_sha256'],
         split_sha256=data['split_sha256'],pilot=False,encoder_config_sha256=CONFIG,encoder_fingerprint=FINGERPRINT,
         audited_features_sha256=sha(card_table),readiness_sha256=sha(root/'training-readiness.json')))
    log('Release certifier and trainer accepted the full receipt',digest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true',help='Check only the pilot, without issuing a readiness receipt')
    main(parser.parse_args().pilot)
