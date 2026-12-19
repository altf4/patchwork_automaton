"""Audit causal state fidelity in saved native captures without generating training runs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

from .arena_hartford_native import observation_raw
from .arena_state import metadata, counter_name, detail, keyword_groups
from .cache_hartford_native import atomic_json, digest


def check(task):
    source, root, mapping = task
    with (Path(root)/'arena-native-replays.jsonl.gz').open('rb') as stream:
        stream.seek(source['archive_offset'])
        doc=json.loads(gzip.decompress(stream.read(source['archive_bytes'])))
    counts=Counter(captures=1)
    used={row['observation']:row for row in doc['responses'] if row['seat'] in (1,2)}
    for index,row in used.items():
        observation=doc['observations'][index]
        raw=observation_raw(observation,row,{},mapping)
        counts['observations']+=1
        original={o['instanceId']:o for o in observation.get('gameObjects',[])}
        projected={o['id']:o for o in raw['objects']}
        projected.update({seat:raw['players'][seat-1] for seat in (1,2)})
        seen=set()
        for annotation in list(observation.get('persistentAnnotations',()))+list(observation.get('annotations',())):
            if 'AnnotationType_Counter' not in annotation.get('type',()):continue
            identity=annotation.get('id')
            if identity is not None and identity in seen:continue
            if identity is not None:seen.add(identity)
            kinds,amounts=detail(annotation,'counter_type'),detail(annotation,'count')
            if len(kinds)!=1 or len(amounts)!=1 or type(amounts[0]) is not int or amounts[0]<0:continue
            name=metadata()['counter_types'].get(str(kinds[0]))
            name=counter_name(name) if name else 'arena_counter_'+str(kinds[0])
            for identifier in annotation.get('affectedIds',()):
                if identifier not in projected:continue
                if name=='loyalty' and 'loyalty' in original.get(identifier,{}):continue
                assert projected[identifier]['counters'].get(name)==amounts[0]
                counts['checked_counter_snapshots']+=1
        for player in raw['players']:
            for name,value in player['counters'].items():
                if value:counts['player_counter:'+name]+=1
        for obj in raw['objects']:
            source_obj=original[obj['id']]
            assert obj['_arena_unique_abilities']==source_obj.get('uniqueAbilities')
            expected=0
            for ability in source_obj.get('uniqueAbilities',()):
                bit=keyword_groups().get(ability.get('grpId'))
                if bit is not None:expected|=1<<bit
            assert obj['keywords']==expected
            counts['objects']+=1
            counts['live_ability_lists']+='uniqueAbilities' in source_obj
            counts['unknown_keyword_lists']+='uniqueAbilities' not in source_obj
            counts['nonzero_keyword_masks']+=bool(obj['keywords'])
            for name,value in obj['counters'].items():
                if value:
                    counts['counter:'+name]+=1
            for ability in source_obj.get('uniqueAbilities',[]):
                group=ability.get('grpId')
                counts['ability_identities']+=1
                counts['ability_text_known']+=str(group) in metadata()['abilities']
        visible=set(original)
        for packet in raw['stack']:
            counts['stack_entries']+=1
            counts['stack_entries_with_targets']+=bool(packet['targets'])
            counts['unknown_stack_target_sets']+=not packet['targets_known']
            for target in packet['targets']:
                value=target['target']
                if 'Player' not in value:
                    assert next(iter(value.values())) in visible
                counts['stack_targets']+=1
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--captures',type=int)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    mapping={int(k):v for k,v in json.load(gzip.open(args.source/'arena-card-map.json.gz','rt')).items()}
    captures=[json.loads(line) for line in gzip.open(args.source/'captures.jsonl.gz','rt')]
    if args.captures is not None:
        captures=captures[:args.captures]
    counts=Counter();started=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for value in pool.map(check, ((s,str(args.source),mapping) for s in captures),chunksize=4):
            counts.update(value)
    args.output.mkdir(parents=True,exist_ok=True)
    result=dict(success=True,counts=dict(counts),metadata_sha256=metadata()['sha256'],
                source_dataset_sha256=digest(args.source/'dataset.json'),
                code_sha256={name:digest(Path(__file__).with_name(name)) for name in
                    ('audit_arena_state.py','arena_state.py','arena_hartford_native.py')},
                seconds=time.monotonic()-started,
                limitations=[
                    'Arena ability identities and available text are retained; engine slot equivalence is unverified and never guessed.',
                    'Missing live ability lists and partial counter states are unknown, not printed-state substitutes.',
                    'This audit checks recorded source facts and projection; it does not prove complete cross-engine state equivalence.'])
    atomic_json(args.output/'state-audit.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
