import gzip,json,collections,math,statistics,pathlib,datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path('patchwork_automaton/docs/benchmarks/standard-ppo-100000-compact-2026-10-28/selfplay-250k'); D=json.load(gzip.open(P/'evaluation-games.json.gz','rt')); skip={2285,2304}; results={}; audits={}
for name,obj in D.items():
 rows=obj['rows']; man=obj['manifest']; assert obj['guard']['status']=='exited' and obj['guard']['exit_code']==0
 duel=name=='head-to-head'; cells=man['cell_names' if duel else 'cells']; expected=7198 if name=='tactical-treatment250' else 7200
 assert len(rows)==expected and len(cells)==18
 per=collections.defaultdict(list)
 for x in rows: per[x['cell']].append(x)
 assert set(per)==set(cells)
 for ci,cell in enumerate(cells):
  data=per[cell]; ix={x['index'] for x in data}; target=set(range(400)) if duel else set(range(ci*400,(ci+1)*400)); target-=skip if name=='tactical-treatment250' else set(); assert len(data)==len(target) and ix==target,(name,cell)
  for x in data:
   i=x['index']; seat=x['focal_seat' if duel else 'learner_seat']; focal=x['focal_won' if duel else 'learner_won']; start=x['starting_player']; assert seat==i%2 and start==f'P{(i//2)%2}'
   assert x['seed']==man['seed_base']+(ci*400+i if duel else i%400)
   assert x['draw'] or (focal==(x['winner_seat']==seat))
   assert x['status'] in ('win','loss','draw')
  strata=collections.Counter((x['focal_seat' if duel else 'learner_seat'],x['starting_player']) for x in data); assert sum(strata.values())==len(target) and all(98<=n<=100 for n in strata.values())
 totals={}
 for mode in ('sampled','greedy'):
  rr=[x for x in rows if x['cell'].endswith('-'+mode) and not (name in ('tactical-cp200','tactical-control250') and x['index'] in skip)]
  wins=sum(bool(x['focal_won' if duel else 'learner_won']) for x in rr); draws=sum(bool(x['draw']) for x in rr); n=len(rr)
  totals[mode]={'games':n,'wins':wins,'draws':draws,'losses':n-wins-draws,'win_rate':wins/n,'score_rate':(wins+draws/2)/n}
  for dim,key in [('focal_deck','focal_deck' if duel else 'learner_deck'),('opponent_deck','opponent_deck')]:
   totals[mode][dim]={}
   for deck in sorted({x[key] for x in rr}):
    subset=[x for x in rr if x[key]==deck]; w=sum(x['focal_won' if duel else 'learner_won'] for x in subset); dr=sum(x['draw'] for x in subset); totals[mode][dim][deck]={'games':len(subset),'wins':w,'draws':dr,'score_rate':(w+dr/2)/len(subset)}
  totals[mode]['cells']={}
  for cell in cells:
   subset=[x for x in rr if x['cell']==cell]
   if subset:
    w=sum(x['focal_won' if duel else 'learner_won'] for x in subset); dr=sum(x['draw'] for x in subset); totals[mode]['cells'][cell]={'games':len(subset),'wins':w,'draws':dr,'score_rate':(w+dr/2)/len(subset)}
  totals[mode]['starting_role']={}
  for play in (True,False):
   subset=[x for x in rr if (x['starting_player']==f"P{x['focal_seat' if duel else 'learner_seat']}")==play]; w=sum(x['focal_won' if duel else 'learner_won'] for x in subset); dr=sum(x['draw'] for x in subset); totals[mode]['starting_role']['play' if play else 'draw']={'games':len(subset),'wins':w,'draws':dr}
 results[name]=totals; audits[name]={'rows':len(rows),'cells':len(cells),'guard_exit_code':0,'schedule_seeds_roles_outcomes':'passed','checkpoint_sha256':man.get('checkpoint_sha256'),'source_pin_sha256':man.get('frozen_source_pins_sha256',man.get('source_pins',{}).get('sha256'))}
for category in ('tactical','aggro'):
 ctrl=D[category+'-control250']['rows']; tr=D[category+'-treatment250']['rows']; ctrl={(x['cell'],x['index']):x for x in ctrl if x['cell'].endswith('-sampled')}; tr={(x['cell'],x['index']):x for x in tr if x['cell'].endswith('-sampled')}; assert ctrl.keys()==tr.keys()
 clusters=collections.defaultdict(list)
 for key,x in tr.items():
  y=ctrl[key]; assert x['seed']==y['seed'] and x['learner_seat']==y['learner_seat'] and x['starting_player']==y['starting_player']; clusters[x['seed']].append(int(x['learner_won'])-int(y['learner_won']))
 assert len(clusters)==400 and all(len(z)==9 for z in clusters.values()); means=[statistics.mean(z) for z in clusters.values()]; diff=statistics.mean(means); se=statistics.stdev(means)/math.sqrt(400); results[category+'-sampled-paired']={'difference':diff,'clustered_95_ci':[diff-1.96*se,diff+1.96*se],'clusters':400,'pairs':3600}
(P/'results.json').write_text(json.dumps(results,indent=2)+'\n'); (P/'evaluation-audit.json').write_text(json.dumps(audits,indent=2)+'\n')
fig,ax=plt.subplots(1,2,figsize=(10,4.5)); names=['200k','250k control','250k self-play']; colors=['#8996a3','#3a7ca5','#e1794f']
for j,category in enumerate(('tactical','aggro')):
 entries=['tactical-cp200','tactical-control250','tactical-treatment250'] if j==0 else ['aggro-control250','aggro-treatment250']; labels=names if j==0 else names[1:]; cc=colors if j==0 else colors[1:]
 vals=[100*results[e]['sampled']['win_rate'] for e in entries]; ax[j].bar(labels,vals,color=cc); ax[j].set_ylim(0,75); ax[j].set_title('vs tactical' if j==0 else 'vs StandardAggro'); ax[j].set_ylabel('Sampled win rate (%)'); ax[j].bar_label(ax[j].containers[0],fmt='%.2f%%',padding=3); ax[j].tick_params(axis='x',labelrotation=12)
fig.tight_layout(); fig.savefig(P/'sampled-comparison.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4)); vals=[100*results['head-to-head'][m]['win_rate'] for m in ('sampled','greedy')]; ax.bar(['Sampled','Greedy'],vals,color=['#e1794f','#3a7ca5']); ax.axhline(50,color='black',linestyle='--',linewidth=1); ax.set_ylim(40,60); ax.set_ylabel('Self-play 250k win rate (%)'); ax.bar_label(ax.containers[0],fmt='%.2f%%',padding=3); fig.tight_layout(); fig.savefig(P/'head-to-head-cp200'/'win-rates.png',dpi=160);plt.close(fig)
print(json.dumps({k:v for k,v in results.items() if k.endswith('-paired')},indent=2))
