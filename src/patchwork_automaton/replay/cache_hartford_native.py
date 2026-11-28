"""Build resumable packed Hartford shards directly from compressed native captures."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from . import decklist_features, decklist_import
from .arena_hartford_native import Projector, VERSION as ADAPTER_VERSION
from .hartford_native_features import NativeEncoder, PackedBuilder, catalog, VERSION

FAMILIES = ('AssignDamageResp','CancelActionReq','CastingTimeOptionsResp','ChooseStartingPlayerResp',
    'ConcedeReq','DeclareAttackersResp','DeclareBlockersResp','DistributionResp','EffectCostResp',
    'EnterSideboardingReq','GroupResp','MulliganResp','NumericInputResp','OptionalActionResp',
    'OrderResp','PerformActionResp','PerformAutoTapActionsResp','SearchFromGroupsResp','SearchResp',
    'SelectCountersResp','SelectFromGroupsResp','SelectNGroupResp','SelectNResp','SelectReplacementResp',
    'SelectTargetsResp','SetSettingsReq','SubmitAttackersReq','SubmitBlockersReq','SubmitDeckResp',
    'SubmitTargetsReq','UndoReq','unparsed')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');temp.replace(path)


def checked_source(source):
    from .arena_native import SCHEMA
    manifest=json.loads((Path(source)/'dataset.json').read_text())
    if manifest.get('decision_schema')!=SCHEMA:
        raise ValueError('Re-extract the original .json.gz captures with the current native converter before building current shards; '
                         'legacy archives cannot certify stack-target visibility')
    return manifest


def setup(mapping,cards,sidecar,visibility_mode=None,evidence=None):
    global MAPPING,ENCODER,CONTEXT,EVIDENCE
    MAPPING={int(k):v for k,v in mapping.items()};ENCODER=NativeEncoder(cards, visibility_mode=visibility_mode)
    EVIDENCE=decklist_import.load_evidence(evidence)
    CONTEXT={}
    if sidecar:
        for line in gzip.open(sidecar,'rt'):
            item=json.loads(line);CONTEXT[item['capture']]=item


def convert_chunk(task):
    chunk,sources,partitions,source_root,destination,config_hash,reserve,shard_mib=task
    root=Path(destination);target=root/'chunks'/f'{chunk:05d}'
    if (target/'receipt.json').exists():
        receipt=json.loads((target/'receipt.json').read_text())
        if receipt['config_sha256']!=config_hash:raise ValueError('Existing chunk belongs to different adapter/configuration')
        for shard in receipt['shards']:
            for name,info in shard['files'].items():
                if digest(root/shard['path']/name)!=info['sha256']:raise ValueError('Existing shard changed')
        return receipt
    stage=root/'chunks'/f'.{chunk:05d}.partial'
    # Interrupted staging is owned by this chunk; completed chunks are immutable.
    if stage.exists():shutil.rmtree(stage)
    stage.mkdir(parents=True)
    counts=Counter();shards=[];builders={};labels={};meta={};sequence=Counter();matches={}
    def reset(part):
        builders[part]=PackedBuilder();labels[part]=[];meta[part]=[];matches[part]=set()
    for part in ('training','validation'):reset(part)
    def flush(part):
        builder=builders[part]
        if not builder.count:return
        if shutil.disk_usage(root).free < reserve*2**30:raise OSError('Disk reserve reached; stopped before writing another shard')
        arrays=builder.finish()
        arrays['positive']=np.concatenate(labels[part]).astype(np.bool_)
        values=np.asarray(meta[part],np.float64)
        for i,name in enumerate(('capture','response','atomic','family')):arrays[name]=values[:,i].astype(np.int32)
        arrays['sample_weight']=values[:,4].astype(np.float32)
        name=f'{part}-{sequence[part]:03d}';directory=stage/name;directory.mkdir()
        files={}
        for key,array in arrays.items():
            if array.dtype.hasobject:raise ValueError('Object dtype in training cache')
            file=directory/(key+'.npy');np.save(file,array,allow_pickle=False)
            files[file.name]=dict(bytes=file.stat().st_size,sha256=digest(file),dtype=str(array.dtype),shape=list(array.shape))
        shards.append(dict(path=str(target.relative_to(root)/name),partition=part,samples=builder.count,
                           candidates=len(arrays['roles']),bytes=sum(v['bytes'] for v in files.values()),
                           weight=float(arrays['sample_weight'].sum()),files=files,match_ids=sorted(matches[part])))
        sequence[part]+=1;reset(part)
    projector=Projector(MAPPING)
    with (Path(source_root)/'arena-native-replays.jsonl.gz').open('rb') as archive,gzip.open(stage/'coverage.jsonl.gz','wt',compresslevel=6) as ledger:
        for source,partition in zip(sources,partitions,strict=True):
            archive.seek(source['archive_offset']);doc=json.loads(gzip.decompress(archive.read(source['archive_bytes'])))
            supplement=CONTEXT.get(source['index'],{})
            if supplement and supplement['source_sha256']!=source['sha256']:raise ValueError('Choice context belongs to another source')
            part='validation' if partition else 'training'
            mode = ENCODER.visibility_mode
            if mode:
                outside = decklist_import.outside_gameplay(doc)
                gameplay = [r for r in doc['responses'] if r['index'] not in outside]
                games, coverage = decklist_import.eligible_games(EVIDENCE, source, gameplay, ENCODER)
                counts.update(coverage)
            for row in doc['responses']:
                if mode and (row['index'] in outside or (row['match_id'], row['game_number']) not in games):
                    status = 'outside_gameplay' if row['index'] in outside else 'excluded_game'
                    counts['responses'] += 1
                    counts['status:' + status] += 1
                    ledger.write(json.dumps(dict(capture=source['index'], response=row['index'],
                                                 status=status, atomic=0, informative=0)) + '\n')
                    continue
                obs=doc['observations'][row['observation']]
                added=supplement.get('rows',{}).get(str(row['index']),[])
                if added:
                    obs=dict(obs,gameObjects=list(obs.get('gameObjects',[]))+added)
                prompt=None if row['prompt'] is None else doc['prompts'][row['prompt']]
                try:projection=projector.convert(row,obs,prompt)
                except Exception as error:
                    raise RuntimeError(f'Projection failed at capture {source["index"]} row {row["index"]} ({row["response_type"]})') from error
                family=row['response_type'].removeprefix('ClientMessageType_')
                counts['responses']+=1;counts['status:'+projection.status]+=1
                counts['family:'+family+':'+projection.status]+=1
                if projection.detail:counts['detail:'+projection.detail]+=1
                informative=0
                informative_count=sum(1 < len(a.actions) and len(a.positives)<len(a.actions) for a in projection.decisions)
                for index,atom in enumerate(projection.decisions):
                    counts['atomic']+=1
                    if len(atom.actions)==1 or len(atom.positives)==len(atom.actions):
                        counts['forced_or_indifferent_atomic']+=1;continue
                    if mode:
                        atom.raw['decklist_visibility'] = decklist_import.decision_view(doc, row, games, mode)
                    try:record=atom.encode(ENCODER)
                    except Exception as error:
                        raise RuntimeError(f'Encoding failed at capture {source["index"]} row {row["index"]} atom {index}') from error
                    for candidate, semantics in enumerate(record.semantic_audit):
                        if semantics is None:continue
                        prefix='semantic:'+semantics['family']+':'+semantics['status']
                        counts[prefix+':candidates']+=1
                        if candidate in atom.positives:counts[prefix+':positive_candidates']+=1
                    builders[part].append(record)
                    positive=np.zeros(len(atom.actions),np.bool_);positive[list(atom.positives)]=True;labels[part].append(positive)
                    meta[part].append((source['index'],row['index'],index,FAMILIES.index(family),1/informative_count))
                    matches[part].add(row['match_id'] or 'capture:'+str(source['index']))
                    counts['informative_atomic']+=1;counts['partition:'+part]+=1;informative+=1
                    if builders[part].bytes>=shard_mib*2**20 or builders[part].count>=8192:flush(part)
                if informative:counts['informative_responses']+=1;counts['family:'+family+':informative']+=1
                ledger.write(json.dumps(dict(capture=source['index'],response=row['index'],status=projection.status,
                    reason=projection.detail or None,atomic=len(projection.decisions),informative=informative,
                    repaired_objects=len(added)),separators=(',',':'))+'\n')
            counts['captures']+=1
    for part in builders:flush(part)
    receipt=dict(chunk=chunk,config_sha256=config_hash,counts=dict(counts),shards=shards,
                 ledger_sha256=digest(stage/'coverage.jsonl.gz'),bytes=sum(s['bytes'] for s in shards))
    atomic_json(stage/'receipt.json',receipt);stage.replace(target)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--context',type=Path);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--captures',type=int);parser.add_argument('--chunk-captures',type=int,default=64)
    parser.add_argument('--reserve-gib',type=int,default=100);parser.add_argument('--shard-mib',type=int,default=32)
    parser.add_argument('--visibility-mode', choices=tuple(decklist_features.ARM_STATUS))
    parser.add_argument('--decklist-evidence', type=Path, help='Game-one registrations and both viewer histories (JSONL)')
    parser.add_argument('--parent-manifest', type=Path, help='Use this frozen Hartford card vocabulary for decklist packing')
    args=parser.parse_args()
    if args.parent_manifest and not args.visibility_mode:
        parser.error('--parent-manifest requires --visibility-mode')
    if args.decklist_evidence and not args.visibility_mode:
        parser.error('--decklist-evidence requires --visibility-mode')
    checked_source(args.source)
    mapping=json.load(gzip.open(args.source/'arena-card-map.json.gz','rt'))
    cards = catalog(mapping.values())
    if args.parent_manifest:
        manifest = json.loads(args.parent_manifest.read_text())
        cards = manifest['cards']
        if json.loads(json.dumps(NativeEncoder(cards).manifest())) != manifest:
            raise ValueError('Expected the original native v6 parent manifest')
    encoder=NativeEncoder(cards, visibility_mode=args.visibility_mode)
    sources=[json.loads(line) for line in gzip.open(args.source/'captures.jsonl.gz','rt')]
    partitions=np.load(args.source/'capture_partitions.npy',allow_pickle=False)
    if args.captures is not None:sources=sources[:args.captures]
    if len(partitions)<len(sources):raise ValueError('Missing split assignments')
    partitions = partitions[:len(sources)]
    code={path.name:digest(path) for path in Path(__file__).parent.glob('*.py') if path.name.startswith(('arena_hartford_native','arena_state','hartford_native','runtime_213','cache_hartford_native','action_semantics','choice_semantics','native_action_features'))}
    config=dict(representation=VERSION,adapter=ADAPTER_VERSION,encoder=encoder.manifest(),
                source_dataset_sha256=digest(args.source/'dataset.json'),source_archive_sha256=digest(args.source/'arena-native-replays.jsonl.gz'),
                split_sha256=digest(args.source/'capture_partitions.npy'),context_sha256=digest(args.context) if args.context else None,
                code=code,captures=len(sources),chunk_captures=args.chunk_captures,shard_mib=args.shard_mib,families=FAMILIES,
                weighting='Unit total weight per original response with an informative choice')
    if args.visibility_mode:
        config.update(representation=decklist_features.VERSION, visibility_mode=args.visibility_mode,
                      source_capture_ledger_sha256=digest(args.source/'captures.jsonl.gz'),
                      source_card_map_sha256=digest(args.source/'arena-card-map.json.gz'),
                      decklist_evidence_sha256=digest(args.decklist_evidence) if args.decklist_evidence else None)
        code.update({name:digest(Path(__file__).with_name(name))
                     for name in ('decklist_import.py','decklist_features.py')})
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'config.json').exists() and json.loads((args.output/'config.json').read_text())!=json.loads(json.dumps(config)):
        raise ValueError('Cache configuration changed; use a new pilot directory')
    atomic_json(args.output/'config.json',config)
    tasks=iter((i//args.chunk_captures,sources[i:i+args.chunk_captures],partitions[i:i+args.chunk_captures].tolist(),
        str(args.source),str(args.output),config_hash,args.reserve_gib,args.shard_mib) for i in range(0,len(sources),args.chunk_captures))
    count=Counter();shards=[];receipts=[];started=time.monotonic()
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(mapping,encoder.cards,str(args.context) if args.context else None,
            args.visibility_mode, args.decklist_evidence)) as pool:
        pending=[]
        for _ in range(args.workers*2):
            task=next(tasks,None)
            if task is not None:pending.append(pool.submit(convert_chunk,task))
        while pending:
            result=pending.pop(0).result();count.update(result['counts']);shards.extend(result['shards']);receipts.append(result['chunk'])
            progress=dict(counts=dict(count),completed_chunks=receipts,bytes=sum(s['bytes'] for s in shards),seconds=time.monotonic()-started,
                          free_bytes=shutil.disk_usage(args.output).free,total_captures=len(sources))
            atomic_json(args.output/'progress.json',progress)
            print(json.dumps({k:v for k,v in progress.items() if k not in ('counts','completed_chunks')},sort_keys=True),json.dumps(dict(captures=count['captures'],responses=count['responses'],informative=count['informative_responses'])),flush=True)
            task=next(tasks,None)
            if task is not None:pending.append(pool.submit(convert_chunk,task))
    groups={part:set().union(*(set(s['match_ids']) for s in shards if s['partition']==part)) for part in ('training','validation')}
    if groups['training']&groups['validation']:raise ValueError('Match leakage across training/validation')
    if count['responses']!=sum(s['records'] for s in sources):raise ValueError('A response has no coverage receipt')
    atomic_json(args.output/'dataset.json',dict(schema=1,**config,config_sha256=config_hash,counts=dict(count),shards=shards,
        matches={k:len(v) for k,v in groups.items()},bytes=sum(s['bytes'] for s in shards),seconds=time.monotonic()-started))
    if args.visibility_mode:
        decklist_import.audit_cache(args.output/'dataset.json', args.source, args.decklist_evidence, args.context)
    print(json.dumps(dict(complete=True,counts=dict(count),bytes=sum(s['bytes'] for s in shards))),flush=True)


if __name__=='__main__':main()
