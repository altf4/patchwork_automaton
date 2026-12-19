"""Inventory every native response projection, collecting defects before packing."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time
import traceback

from .arena_hartford_native import Projector
from .cache_hartford_native import atomic_json

PROJECTOR=None


def setup(mapping):
    global PROJECTOR
    PROJECTOR=Projector({int(k):v for k,v in mapping.items()})


def chunk(task):
    sources,root=task;counts=Counter();examples={}
    with (Path(root)/'arena-native-replays.jsonl.gz').open('rb') as f:
        for source in sources:
            f.seek(source['archive_offset']);doc=json.loads(gzip.decompress(f.read(source['archive_bytes'])))
            for row in doc['responses']:
                prompt=None if row['prompt'] is None else doc['prompts'][row['prompt']]
                try:
                    result=PROJECTOR.convert(row,doc['observations'][row['observation']],prompt)
                    kind=result.status+':'+result.detail
                    if kind.startswith('source_gap'):
                        examples.setdefault(row['response_type']+' '+kind,dict(capture=source['index'],response=row['index'],payload=row['response'],prompt=prompt))
                    counts['atomic']+=len(result.decisions)
                except Exception as error:
                    kind='ERROR:'+type(error).__name__+':'+str(error)
                    examples.setdefault(row['response_type']+' '+kind,dict(capture=source['index'],response=row['index'],payload=row['response'],prompt=prompt,trace=traceback.format_exc()))
                counts['responses']+=1;counts[row['response_type']+' '+kind]+=1
            counts['captures']+=1
    return counts,examples


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=12);args=parser.parse_args()
    sources=[json.loads(line) for line in gzip.open(args.source/'captures.jsonl.gz','rt')]
    mapping=json.load(gzip.open(args.source/'arena-card-map.json.gz','rt'))
    counts=Counter();examples={};tasks=iter((sources[i:i+64],str(args.source)) for i in range(0,len(sources),64));started=last=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(mapping,)) as pool:
        pending=[]
        for _ in range(args.workers*2):
            task=next(tasks,None)
            if task:pending.append(pool.submit(chunk,task))
        while pending:
            c,e=pending.pop(0).result();counts.update(c)
            for k,v in e.items():examples.setdefault(k,v)
            task=next(tasks,None)
            if task:pending.append(pool.submit(chunk,task))
            if time.monotonic()-last>30:
                atomic_json(args.output/'progress.json',dict(counts=counts,examples=examples,seconds=time.monotonic()-started))
                print(json.dumps(dict(captures=counts['captures'],responses=counts['responses'],error_types=sum('ERROR:' in k for k in examples),seconds=round(time.monotonic()-started))),flush=True);last=time.monotonic()
    atomic_json(args.output/'result.json',dict(counts=counts,examples=examples,seconds=time.monotonic()-started))
    print(json.dumps(dict(complete=True,captures=counts['captures'],responses=counts['responses'],error_types=sum('ERROR:' in k for k in examples))),flush=True)


if __name__=='__main__':main()
