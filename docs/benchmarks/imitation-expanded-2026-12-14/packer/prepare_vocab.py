"""Build a new identity manifest, model-sized embedding tables and sidecar input for the existing Arena replay packer.
Reads the latest RustMage catalogue snapshot. Leaves each original ID, saved model, and native source alone.
"""
from collect_ids import *
import json,unicodedata
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def flat(name):
    name=unicodedata.normalize("NFC",name).replace("’","'").strip()
    return 'All Good Things...' if name=='All Good Things . . .' else name
def front(name):return flat(name.split(' // ')[0])
def keys(d):return {int(k):v for k,v in d.items()}
rev=Path('RUSTMAGE_REVISION').read_text().strip()
assert rev=='ed9af172673b102f36d5bfaa252f8714fd540354'
cat=Path('data/catalogue-identities.json');cov=Path('data/standard/coverage.json')
assert sha(cat)=='0dc53179042fa03e3ca40f0f02c1f4b8e3f5853de902abb4264de97f61fda6d1'
assert sha(cov)=='320fa10f3fa342fd4b63fe3f341cb1f3f712e99da6fb8a8cb11a9e5c893f86ac'
cc=load(cat);cur=load(cov);prev=load(Path('previous-coverage.json'))
def supported(data):return {x['name'] for x in data['cards'] if x['implemented'] and x['standard_legal']}
old_ok,ok=supported(prev),supported(cur)
implemented={x['name'] for x in cur['cards'] if x['implemented']}
assert len(ok)==cur['implemented_standard_cards']
aliases=dict(cc['aliases'])
def canonical(name):
    nm=flat(name)
    if nm in implemented:return nm
    if nm in aliases:
        resolved=cc['cards'][aliases[nm]]
        assert resolved['index']==aliases[nm]
        return resolved['name']
    return None
cfg=load(P/'converter/encoder.json')
baseline=cfg['encoder']['cards']; vocab=set(baseline)
assert len(vocab)==len(baseline)==17976
assert baseline==load(P/'seeds/42/best.manifest.json')['cards']
native=load(N/'dataset.json')
assert sha(N/'arena-card-map.json.gz')==native['card_map']['sha256']
am=keys(load(N/'arena-card-map.json.gz'))
ar=P/'expanded-pool/replays/analysis/deck-archetypes'
r=keys(load(ar/'references.json.gz')['extra_arena_ids'])
e=keys(load(ar/'expanded/reference-update.json.gz')['extraCardData']['ids'])
assert not (set(am)&(set(r)|set(e))) and all(e[k]==r[k] for k in set(r)&set(e))
extra=r|e
stats=load(Path('all-ids.json'))
bykey={tag:dict(stats[tag]) for tag in ('initial','main','side','seen','cast')}
raw=set().union(*bykey.values())
related=defaultdict(set)
for (kind,h),count in stats['other']:related[kind].add(h)
raw.update(set().union(*(hs for t,hs in related.items() if t not in ('GameObjectType_Token','GameObjectType_Emblem','GameObjectType_TriggerHolder'))))
new={};why={};unresolved=[]
for gid in sorted(set(extra)&raw):
    src=extra[gid]
    name=canonical(src)
    assert name and name in implemented,(gid,src,name)
    new[gid]=name;why[gid]='Supplemental Arena ID + latest RustMage catalogue'
assert all(k not in am for k in new)
title=defaultdict(set);by_title=defaultdict(set)
for (gid,t),ct in stats['title']:
    title[gid].add(t)
    if gid in am or gid in new:
        name=canonical(am.get(gid,new.get(gid)))
        if name:by_title[t].add(name)
# 87461 has a shared title across several transformed objects. Verify it on a pristine basic instance.
assert 87461 in raw
file=(P/'raw-files.txt').read_text().splitlines()[4869]
log=load(P/'raw'/file)['log']
import re
proof=False
for chunk in log.split('[UnityCrossThreadLogger]'):
    if '87461' not in chunk or 'GreToClientEvent' not in chunk:continue
    try:b=orjson.loads(chunk.partition('\n')[2])
    except ValueError:continue
    for msg in b.get('greToClientEvent',{}).get('greToClientMessages',()):
        for o in msg.get('gameStateMessage',{}).get('gameObjects',()):
            if o.get('grpId')==87461 and o.get('name')==647 and o.get('superTypes')==['SuperType_Basic'] and o.get('subtypes')==['SubType_Forest'] and o.get('cardTypes')==['CardType_Land'] and any(z.get('grpId')==1005 for z in o.get('uniqueAbilities',[])):
                proof=True
assert proof and 'Forest' in by_title[647] and 'Forest' in implemented
new[87461]='Forest';why[87461]='Observed Basic Land — Forest with printed Forest mana ability and matching title'
for gid in sorted(raw-set(am)-set(new)):
    pool={n for tid in title[gid] for n in by_title[tid]}
    if len(title[gid])==1 and len(pool)==1 and pool<=implemented:
        new[gid]=next(iter(pool));why[gid]='Unique shared Arena title in training logs + implemented name'
    else:unresolved.append([gid,sorted(title[gid]),sorted(pool)])
print('unresolved',unresolved,flush=True)
mapping=am|new
def ident(n):return cfg['aliases'].get(n,n)
addition=sorted({ident(n) for n in new.values()}-vocab)
cards=baseline+addition
initial_names={front(mapping[g]) for g in bykey['initial']}
previous_gap=sorted({ident(n) for n in initial_names}-vocab)
assert len(initial_names)==3180 and len(previous_gap)==236
assert initial_names<={front(k) for k in ok} and initial_names<={front(k) for k in old_ok}
assert set(previous_gap)<=set(addition)
assert all(ident(n) in set(cards) for n in new.values())
assert all(n in implemented for n in addition)
assert set(addition)<=set(aliases)
print('new ids',len(new),'new names',len(addition),'old gaps',len(previous_gap))
def base_code(g):return g in am and ident(am[g]) in vocab
updated=set(cards)
def updated_code(g):return g in mapping and ident(mapping[g]) in updated
known_old={k for k in raw if base_code(k)}; known_new={k for k in raw if updated_code(k)}
summary={}
for tag,data in bykey.items():
    current=set(data)
    summary[tag]=dict(distinct_arena_ids=len(data),old_unknown_ids=len(current-known_old),unknown_ids_remaining=sorted(current-known_new),added_id_count=len(current&set(new)))
summary['all']={}
for row in map(orjson.loads,gzip.open('train-ids.jsonl.gz')):
    i,*zones=row
    for key,values in zip([*bykey,'all'],[*zones,set().union(*zones)]):
        if not values:continue
        z=summary[key];z['captures']=z.get('captures',0)+1
        if not known_old.issuperset(values):z['with_unknown_before']=z.get('with_unknown_before',0)+1
        if not known_new.issuperset(values):z['with_unknown_after']=z.get('with_unknown_after',0)+1
for z in summary.values():
    for key in ['with_unknown_before','with_unknown_after']:z.setdefault(key,0)
assert summary['initial']['captures']==119581
print('summary',summary)
print('object classes',Counter([key[0] for key,n in stats['other']]).most_common(16))
write(Path('unresolved.json'),unresolved)
# An untitled object 4 appears as an anonymous card object with no card types. Never assign it a guessed identity.
opaque={g for g,t,p in unresolved if g==4 and not t and g not in set(bykey['cast'])|set(bykey['main'])|set(bykey['side'])}
assert {g for g,t,p in unresolved}==opaque,unresolved
assert not any(summary[k]['with_unknown_after'] for k in ('initial','main','side','cast'))
root=Path.home()/'benchmarks/arena-imitation-pr688-fresh-20261123'
protocol=load(root/'protocol.json')
runtime=Path(protocol['live_runtime_path'])
os.environ.update(KERAS_BACKEND="tensorflow",CUDA_VISIBLE_DEVICES="-1",TF_CPP_MIN_LOG_LEVEL="3",TF_NUM_INTEROP_THREADS="1",TF_NUM_INTRAOP_THREADS="1",RUSTMAGE_ROOT=str(runtime),RUSTMAGE_LIBRARY=str(runtime/"librustmage.so"),PATCHWORK_RUSTMAGE_RUNTIME_REVISION=protocol['live_runtime']['revision'])
sys.path[:0]=[str(root/'project/src'),str(root/'project')]
from patchwork_automaton.replay.hartford_native_features import NativeEncoder
from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic
base=NativeEncoder(baseline);enc=NativeEncoder(cards)
assert base.manifest()['fingerprint']==cfg['encoder']['fingerprint']==protocol['encoder_fingerprint']
assert all(base.base.identity_id(k)==enc.base.identity_id(k) for k in baseline)
assert all(enc.base.identity_id(mapping[k])>0 for k in raw-opaque)
assert all(enc.base.identity_id(n)==k+1 for k,n in enumerate(cards) if k>=len(baseline))
newmanifest=enc.manifest()
assert newmanifest['fingerprint']!=cfg['encoder']['fingerprint']
model=HartfordNativeActorCritic(enc.cards)
model(model.example_inputs())
assert len(model.native_cards)==len(cards)
# Only the encoder identity vocabulary changes; do not assert live support for a new engine schema.
cfg['encoder']=newmanifest
folder=Path('input');folder.mkdir(exist_ok=True)
out=folder/'native';out.mkdir(exist_ok=True)
for file in ['arena-native-replays.jsonl.gz','captures.jsonl.gz','capture_partitions.npy','capture_groups.jsonl.gz']:
    original=(N/file).resolve(strict=True)
    dest=out/file
    if dest.exists():assert dest.resolve()==original
    else:dest.symlink_to(original)
for file,contents in [(folder/'encoder.json',cfg),(folder/'arena-card-map.json',{str(k):v for k,v in mapping.items()})]:
    file.write_text(json.dumps(contents,ensure_ascii=False,separators=(',',':'),allow_nan=False))
mapout=out/'arena-card-map.json.gz'
mapout.write_bytes(gzip.compress((folder/'arena-card-map.json').read_bytes(),mtime=0))
native['card_map']['sha256']=sha(mapout)
if 'bytes' in native['card_map']:native['card_map']['bytes']=mapout.stat().st_size
write(out/'dataset.json',native)
outcome=dict(rustmage_source=rev,catalogue_version=cur['catalogue_version'],catalogue_sha256=sha(cat),coverage_sha256=sha(cov),prior_h2h_source='91a7111f4d2557fb9a7f92c8d194b979c158ba67',
             initial_main_names=len(initial_names),implemented_previous=len(initial_names&{front(k) for k in old_ok}),implemented_latest=len(initial_names&{front(k) for k in ok}),missing_initial_names_before=len(previous_gap),
             unresolved=unresolved,other_unmapped_by_kind={k:sorted(ids-set(mapping)) for k,ids in related.items()},added_arena_ids=len(new),added_names=len(addition),old_size=len(baseline),new_size=len(cards),input_id_prefix_preserved=True,
             encoder_config_sha256=sha(folder/'encoder.json'),arena_map_sha256=sha(mapout),old_fingerprint=protocol['encoder_fingerprint'],fingerprint=newmanifest['fingerprint'],
             coverage=summary,model_smoke_test=True,old_schema=227,latest_schema=255,
             scope='Contributing training captures only. Every registered deck, sideboard, eligible visible card object and player cast. Generated objects such as tokens, abilities and concealed identities are separate. Counts are mapped identities, not measured model accuracy. The existing imitation packer retains its own runtime contract. No live migration or training in this script.',
             additions=addition,indices={str(k):dict(name=new[k],method=why[k],model_id=enc.base.identity_id(new[k])) for k in new})
write(Path('coverage.json'),outcome)
print('READY',len(addition),len(new),len(cards),newmanifest['fingerprint'])
