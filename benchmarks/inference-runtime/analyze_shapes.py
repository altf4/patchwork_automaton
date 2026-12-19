"""Summarize live inference shapes from the instrumented 240-game run."""
from collections import Counter
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
out=ROOT/'results'/'shapes'
p=json.loads((out/'summary.json').read_text())
g=json.loads((out/'guard-status.json').read_text())
assert p['status']=='complete' and p['onednn']=='0' and not p['onednn_runtime']
assert g['status']=='exited' and g['exit_code']==0
all_shapes=Counter(); replicas=[]
for runner,(before,after) in enumerate(zip(p['replica_before'],p['replica_after'])):
    for role in ('learner','opponent'):
        old=before[role]['replicas'][0]['shape_counts']
        new=after[role]['replicas'][0]['shape_counts']
        difference=Counter({k:v-old.get(k,0) for k,v in new.items() if v-old.get(k,0)>0})
        assert sum(difference.values())==after[role]['calls']-before[role]['calls']
        all_shapes.update(difference)
        replicas.append(dict(runner=runner,role=role,calls=sum(difference.values()),unique=len(difference),
                             new_since_warmup=len(set(difference)-set(old))))
result=dict(games=p['games'],phase_wall_seconds=p['wall_seconds'],instrumented=True,
    shape_dimensions=['batch','entities','semantic_sequence','candidates','history'],
    calls=sum(all_shapes.values()),unique_shapes=len(all_shapes),
    shape_singletons=sum(n==1 for n in all_shapes.values()),replicas=replicas,
    most_common=[dict(shape=k,calls=v) for k,v in all_shapes.most_common(10)],
    note='These are actual padded batch shapes at four replicas over the timed portion; not an XLA playback test.')
(out/'shape-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
