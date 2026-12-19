import pathlib,json,collections,hashlib
D=pathlib.Path('/home/altf4/benchmarks/standard-ppo-100000-compact-20261028/selfplay-250k-20261029/head-to-head-cp200-selfplay250-20261030')
p=D/'full'; m=json.loads((p/'results/manifest.json').read_text()); g=json.loads((p/'guard/guard-status.json').read_text()); assert g['status']=='exited' and g['exit_code']==0
assert hashlib.sha256(pathlib.Path(m['source_pins']['path']).read_bytes()).hexdigest()==m['source_pins']['sha256']
for r in (200,250):
 q=D/'checkpoints'/f'round-{r:04d}'; assert hashlib.sha256((q/'policy.keras').read_bytes()).hexdigest()==m['checkpoint_sha256'][str(r)]['policy']; assert hashlib.sha256((q/'policy.manifest.json').read_bytes()).hexdigest()==m['checkpoint_sha256'][str(r)]['manifest']
inf=json.loads((p/'results/round-0200/inference.json').read_text())
for v in inf.values():
 assert v['device']=='/CPU:0' and len(v['replicas'])==2
 assert all(t['visible_gpus']==[] and t['device']=='/CPU:0' and t['weights_sha256']==v['weights_sha256'] for t in v['replicas'])
a=collections.defaultdict(collections.Counter); ids=set(); totals=collections.Counter(); draws=[]
for ci,cell in enumerate(m['cell_names']):
 rows=[]
 for f in (p/'results/round-0200'/cell/'parts').glob('part-*.json'):
  part=json.loads(f.read_text()); assert sorted(part['indices'])==sorted(x['index'] for x in part['games']); rows.extend(part['games'])
 assert len(rows)==400 and {x['index'] for x in rows}==set(range(400)),cell
 strata=collections.Counter()
 for x in rows:
  i=x['index']; assert x['seed']==m['seed_base']+ci*400+i and x['seed'] not in ids; ids.add(x['seed'])
  assert x['focal_seat']==i%2 and x['starting_player']==f'P{(i//2)%2}'; strata[(x['focal_seat'],x['starting_player'])]+=1
  assert x['status'] in ('win','loss','draw') and x['opponent_round']==200 and not x['trajectories']
  assert cell==f"{x['focal_deck']}-vs-{x['opponent_deck']}-{x['mode']}"
  assert x['focal_won']==(x['status']=='win') and x['draw']==(x['status']=='draw')
  if x['status']!='draw': assert (x['winner_seat']==x['focal_seat'])==(x['status']=='win')
  mode=x['mode']; totals[mode+':'+x['status']]+=1
  a[mode+'/'+x['focal_deck']][x['status']]+=1
  a[mode+'/on_play' if x['starting_player']==f"P{x['focal_seat']}" else mode+'/on_draw'][x['status']]+=1
  if x['draw']: draws.append({k:v for k,v in x.items() if k not in ('actions','trajectories')})
 assert set(strata.values())=={100} and len(strata)==4
print(json.dumps({'totals':dict(totals),'breakdown':{k:dict(v) for k,v in a.items()},'draws':draws,'rows':len(ids),'cells':len(m['cell_names'])},indent=2))
