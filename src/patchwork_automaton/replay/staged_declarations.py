"""Concrete cost choices from earlier offers and pinned native cost ordering.

Arena's hybrid symbols do not select an engine cost route. The payment is a
set-valued label over compatible routes, never a source of candidate costs.
"""
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json

COLORS=('White','Blue','Black','Red','Green','Colorless','Generic')


@lru_cache(maxsize=1)
def metadata():
    blob=files('patchwork_automaton').joinpath('data/staged-cost-templates.json.gz').read_bytes()
    return dict(json.loads(gzip.decompress(blob)),sha256=hashlib.sha256(blob).hexdigest())


def alternatives(rows):
    """Expand only ordinary colored/generic hybrid symbols, with a fixed bound."""
    if not rows:return None
    values={(0,)*7}
    for row in rows:
        count=row.get('count');colors=row.get('color',[])
        if type(count) is not int or not 0<=count<=64 or not colors:return None
        names=[c.removeprefix('ManaColor_') for c in colors]
        if any(c not in COLORS for c in names) or len(set(names))!=len(names):return None
        if len(names)>1 and 'Generic' in names:return None  # twobrid needs symbol weights
        for _ in range(count):
            values={tuple(n+int(i==COLORS.index(c)) for i,n in enumerate(v)) for v in values for c in names}
            if len(values)>256:return None
    return [dict(colored=list(v[:6]),generic=v[6]) for v in sorted(values)]


def compatible(cost,paid):
    return sum(paid)==sum(cost['colored'])+cost['generic'] and all(p>=c for p,c in zip(paid,cost['colored'],strict=True))


def declaration(row,obs,prompt,following):
    from .staged_replay import details, PAID_COLORS
    chosen=row.get('response',{}).get('performActionResp',{}).get('actions',[])
    if len(chosen)!=1 or chosen[0].get('actionType')!='ActionType_Cast':return None
    selected=chosen[0];origin=selected.get('instanceId')
    obj=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==origin),{})
    group=obj.get('grpId',selected.get('grpId'))
    template=metadata()['groups'].get(str(group))
    if not template or template['guard']!='None':return None
    # A typed unguarded hybrid route must agree with its observed cast cost.
    # Conditional, discounted, and material alternatives need separate proofs.
    offers=[o for o in prompt.get('actionsAvailableReq',{}).get('actions',[])
            if o.get('actionType')=='ActionType_Cast' and o.get('instanceId')==origin]
    matching=[o for o in offers if o.get('alternativeGrpId')==selected.get('alternativeGrpId')]
    if len(matching)!=1:return None
    options=alternatives(matching[0].get('manaCost',[]))
    costs=template['costs']
    if not options or any(c not in costs for c in options):return None
    normal=[o for o in offers if not o.get('alternativeGrpId')]
    expected=[c for c in costs if c not in template['evoke_costs']]
    if len(normal)>1:return None
    if normal and alternatives(normal[0].get('manaCost',[]))!=sorted(expected,key=lambda c:(*c['colored'],c['generic'])):return None
    if not normal and not selected.get('alternativeGrpId'):return None
    if selected.get('alternativeGrpId') and any(c not in template['evoke_costs'] for c in options):return None
    zones={z['zoneId']:z['type'] for z in obs.get('zones',[])}
    if zones.get(obj.get('zoneId'))!='ZoneType_Hand':return None
    result=dict(version=1,origin=origin,group=group,costs=costs,positives=[],selected=None,
                reason='declaration_commit_unwitnessed')
    source=origin;paid=[0]*6;previous=row.get('game_state_id');state_ids=[]
    for state in following:
        if state.get('prevGameStateId')!=previous:return result
        previous=state['gameStateId'];state_ids.append(previous)
        for event in state.get('annotations',[]):
            kinds=event.get('type',[]);d=details(event)
            if 'AnnotationType_ObjectIdChanged' in kinds and d.get('orig_id')==[source]:
                new=d.get('new_id',[])
                if len(new)!=1:return result
                source=new[0]
            if 'AnnotationType_ManaPaid' in kinds and event.get('affectedIds')==[source]:
                color=d.get('color',[]);amount=d.get('count',[1])
                if len(color)!=1 or color[0] not in PAID_COLORS or len(amount)!=1 or amount[0]<1:return result
                paid[PAID_COLORS[color[0]]]+=amount[0]
            if ('AnnotationType_UserActionTaken' in kinds and event.get('affectedIds')==[source]
                    and d.get('actionType')==[1] and event.get('affectorId')==row['seat']):
                positives=[i for i,c in enumerate(costs) if c in options and compatible(c,paid)]
                if not positives:return dict(result,reason='declaration_payment_mismatch')
                return dict(result,source=source,positives=positives,selected=positives[0],
                            payment=paid,following_state_ids=state_ids,reason='verified_cost_declaration')
    return result


def expand(projector):
    from .arena_hartford_native import SourceGap
    declaration=projector.row.get('_staged_declaration')
    if not declaration:return
    if not declaration['positives']:
        projector.staged_detail='staged_announcement_partial:'+declaration['reason']
        return  # The already verified announcement remains a valid prefix.
    raw=projector.raw;source=declaration['origin']
    projector.source(source)
    for obj in raw['objects']:
        if obj['id']==source:obj['zone']='Stack'
    player=raw['players'][projector.row['seat']-1]
    if player.get('hand_count') is not None:player['hand_count']-=1
    raw['mana_payment']=None
    raw['_staged_context']={'staged.known':True,'staged.present':True,'staged.own':True,'staged.stage.declare':True}
    raw['cost_choices']=[dict(index=i,cost=deepcopy(c)) for i,c in enumerate(declaration['costs'])]
    projector.emit('spell_cost',[dict(kind='ChooseSpellCost',cost=i) for i in range(len(declaration['costs']))],declaration['positives'])
