"""Inspect CPU TensorFlow XPlane event categories and durations."""
import argparse,collections,json
from pathlib import Path
from tensorflow.tsl.profiler.protobuf import xplane_pb2
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);a=p.parse_args()
s=xplane_pb2.XSpace();s.ParseFromString(a.trace.read_bytes())
for plane in s.planes:
 print('PLANE',plane.name,'lines',len(plane.lines),'event_types',len(plane.event_metadata))
 totals=collections.Counter();counts=collections.Counter()
 for line in plane.lines:
  print('LINE',line.id,repr(line.name),'events',len(line.events))
  for e in line.events:
   name=plane.event_metadata[e.metadata_id].name
   totals[name]+=e.duration_ps/1e12;counts[name]+=1
 print('TOP EVENTS',json.dumps([dict(name=k,seconds=v,calls=counts[k]) for k,v in totals.most_common(25)],indent=2))
