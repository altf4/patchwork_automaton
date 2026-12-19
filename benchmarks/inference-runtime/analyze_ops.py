"""Summarize CPU operation events from the isolated XPlane trace."""
import argparse,collections,json,re
from pathlib import Path
from tensorflow.tsl.profiler.protobuf import xplane_pb2
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
s=xplane_pb2.XSpace();s.ParseFromString(a.trace.read_bytes())
by_type=collections.Counter();by_group=collections.Counter();by_gru=collections.Counter();count=collections.Counter();events=0
for plane in s.planes:
 if plane.name!='/host:CPU':continue
 for line in plane.lines:
  if not line.name.startswith('tf_Compute/'):continue
  for e in line.events:
   name=plane.event_metadata[e.metadata_id].name
   if ':' not in name or not (name.startswith('policy_network_1/') or name.startswith('value_network_1/')):continue
   path,kind=name.rsplit(':',1)
   duration=e.duration_ps/1e12
   events+=1;by_type[kind]+=duration;count[kind]+=1
   group='actor' if path.startswith('policy_network_1/') else 'critic'
   by_group[group]+=duration
   match=re.search(r'/(gru(?:_\d+)?(?:_1)?)/',path)
   if match:by_gru[group+'/'+match.group(1)]+=duration
out=dict(note='Summed durations of named TensorFlow ops on compute threads from an isolated, instrumented batch-of-six trace. Op durations may overlap and are not shares of playback wall time; executor/scheduling and unnamed ops are excluded.',events=events,
    seconds_by_network=dict(by_group),seconds_by_gru_path=dict(by_gru),
    op_types=[dict(op=k,seconds=v,events=count[k]) for k,v in by_type.most_common()])
if a.output:a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
