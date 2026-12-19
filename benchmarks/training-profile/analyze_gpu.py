"""Summarize GPU trace activity in the isolated training profile."""
import argparse,collections,json
from pathlib import Path
from examples.analyze_ppo_update_profile import gpu_events

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trace-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
paths=sorted(a.trace_root.rglob('*.xplane.pb'))
if not paths:raise RuntimeError('No TensorFlow XPlane trace')
events,planes,errors=gpu_events(paths)
def union(values):
    merged=[]
    for start,end in sorted(values):
        if merged and start<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],end)
        else:merged.append([start,end])
    return sum(end-start for start,end in merged)
counts=collections.Counter(e['kind'] for e in events)
kernel_time=collections.Counter();kernel_count=collections.Counter();op_time=collections.Counter();optimizer_ops=collections.Counter()
categories=collections.defaultdict(lambda:{'calls':0,'summed_kernel_seconds':0.})
for event in events:
 if event['kind']=='kernel':
  kernel_time[event['name']]+=event['seconds'];kernel_count[event['name']]+=1
  if event['tf_op']:op_time[event['tf_op']]+=event['seconds']
  op=event['tf_op'].lower()
  if not op:category='unattributed'
  elif 'gradient_tape' in op or 'backprop' in op or '/gradients/' in op:category='backprop_tagged'
  elif 'adam' in op or 'resourceapply' in op:category='optimizer_tagged'
  elif op.startswith('policy_network_') or op.startswith('value_network_'):category='network_other_tagged'
  else:category='other_tagged'
  categories[category]['calls']+=1;categories[category]['summed_kernel_seconds']+=event['seconds']
  if category=='optimizer_tagged':optimizer_ops[event['tf_op']]+=1
result=dict(status='complete',files=[str(x) for x in paths],events=len(events),counts=dict(counts),planes=planes,errors=errors,
 earliest_event=min((e['start'] for e in events),default=None),
 latest_event=max((e['end'] for e in events),default=None),
 observed_event_span_seconds=max((e['end'] for e in events),default=0)-min((e['start'] for e in events),default=0),
 activity_union_seconds=union([(e['start'],e['end']) for e in events]),
 kernel_union_seconds=union([(e['start'],e['end']) for e in events if e['kind']=='kernel']),
 sum_kernel_seconds=sum(e['seconds'] for e in events if e['kind']=='kernel'),
 kernel_name_categories=dict(categories),
 top_optimizer_operations=[dict(name=k,calls=v) for k,v in optimizer_ops.most_common(12)],
 top_kernels=[dict(name=k,seconds=v,calls=kernel_count[k]) for k,v in kernel_time.most_common(20)],
 top_tensorflow_ops=[dict(name=k,seconds=v) for k,v in op_time.most_common(20)],
 note='GPU activity is a bounded trace window; kernels on different streams can overlap, so summed kernel times are not additive wall time.')
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
