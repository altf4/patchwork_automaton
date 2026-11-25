"""Expand automatic payments embedded in an Arena cast response.

The virtual payment input is derived from the prior observation and the chosen
announcement. Future incarnation IDs and zone transfers are checked only in a
certificate; the synthetic input keeps the original physical card ID.
"""
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
from importlib.resources import files
import json


@lru_cache(maxsize=1)
def metadata():
    blob=files('patchwork_automaton').joinpath('data/staged-announcement-templates.json.gz').read_bytes()
    return dict(json.loads(gzip.decompress(blob)),sha256=hashlib.sha256(blob).hexdigest())


def prepare(row,obs,prompt):
    from .staged_replay import COLORS, cost_request
    selected=row.get('response',{}).get('performActionResp',{}).get('actions',[])
    if len(selected)!=1:return None,'batched_announcement'
    action=selected[0];origin=action.get('instanceId')
    if action.get('actionType')!='ActionType_Cast':
        return None,'announcement_route_requires_expansion'
    obj=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==origin),{})
    template=metadata()['groups'].get(str(obj.get('grpId')),{} )
    if template.get('engine_error'):return None,'native_announcement_panics'
    declaration = row.get('_staged_declaration', {})
    declared = template.get('initial_decision')=='spell_cost' and declaration.get('selected') is not None
    if action.get('alternativeGrpId') and not declared:
        return None,'announcement_route_requires_expansion'
    if not (template.get('additional_cost')=='None'
            and template.get('x_symbols')==0 and template.get('alternative_guard')=='None'
            and (declared or (template.get('initial_decision')=='pay_costs'
                 and len(template.get('normal_costs',[]))==1 and not template.get('evoke_costs')))):
        return None,'announcement_declarations_require_expansion'
    offers=prompt.get('actionsAvailableReq',{}).get('actions',[])
    matching=[o for o in offers if o.get('actionType')=='ActionType_Cast' and o.get('instanceId')==origin
              and o.get('alternativeGrpId') == action.get('alternativeGrpId')]
    if len(matching)!=1:return None,'announcement_offer_missing'
    rows=[dict(c,objectId=origin) for c in matching[0].get('manaCost',[])]
    if declared:
        cost = declaration['costs'][declaration['selected']]
        rows = [dict(objectId=origin, color=['ManaColor_'+color], count=v)
                for color, v in zip((*COLORS,'Generic'), [*cost['colored'],cost['generic']], strict=True) if v]
        if not rows:
            rows = [dict(objectId=origin, color=['ManaColor_Generic'], count=0)]
    if not rows and template['normal_costs']==[dict(colored=[0]*6,generic=0)]:
        rows=[dict(objectId=origin,color=['ManaColor_Generic'],count=0)]
    cost,_=cost_request(dict(manaCost=rows))
    if cost is None:return None,'announcement_cost_not_concrete'
    hand=next((z for z in obs.get('zones',[]) if z['zoneId']==obj.get('zoneId') and z.get('type')=='ZoneType_Hand'),None)
    stack=next((z for z in obs.get('zones',[]) if z.get('type')=='ZoneType_Stack'),None)
    if hand is None or stack is None or obj.get('controllerSeatId')!=row['seat']:
        return None,'announcement_source_unavailable'
    solution=action.get('autoTapSolution',{'autoTapActions':[]})
    revealed=any(a.get('type')==['AnnotationType_InstanceRevealedToOpponent'] and a.get('affectorId')==origin
                 and a.get('affectedIds')==[origin] for a in obs.get('persistentAnnotations',[]))
    virtual=deepcopy(obs)
    for o in virtual['gameObjects']:
        if o['instanceId']==origin:o['zoneId']=stack['zoneId']
    for z in virtual['zones']:
        if z['zoneId']==hand['zoneId']:
            if 'objectInstanceIds' in z:z['objectInstanceIds']=[i for i in z['objectInstanceIds'] if i!=origin]
            if 'objectCount' in z:z['objectCount']-=1
        if z['zoneId']==stack['zoneId']:
            z['objectInstanceIds']=[*z.get('objectInstanceIds',[]),origin]
            if 'objectCount' in z:z['objectCount']+=1
        if revealed and z.get('type')=='ZoneType_Revealed' and z.get('ownerSeatId')==row['seat']:
            if 'objectInstanceIds' in z:z['objectInstanceIds']=[i for i in z['objectInstanceIds'] if i!=origin]
            if 'objectCount' in z:
                if z['objectCount']<1:return None,'announcement_reveal_count_missing'
                z['objectCount']-=1
    virtual['persistentAnnotations']=[a for a in virtual.get('persistentAnnotations',[])
        if not (a.get('affectedIds')==[origin] and
            (a.get('type')==['AnnotationType_EnteredZoneThisTurn'] and a.get('affectorId')==hand['zoneId']
             or a.get('type')==['AnnotationType_InstanceRevealedToOpponent'] and a.get('affectorId')==origin))]
    payment_prompt=dict(payCostsReq=dict(manaCost=rows,paymentActions=dict(actions=[o for o in offers if o.get('actionType')=='ActionType_Activate_Mana']),
        autoTapActionsReq=dict(autoTapSolutions=[solution])))
    if cost==dict(colored=[0]*6,generic=0):payment_prompt['payCostsReq']['paymentActions']['actions']=[]
    payment_row={k:deepcopy(v) for k,v in row.items() if not k.startswith('_staged_')}
    payment_row.update(response_type='ClientMessageType_PerformAutoTapActionsResp',response=dict(performAutoTapActionsResp={}),
                       _staged_input=dict(source=origin,cost=cost))
    return (payment_row,virtual,payment_prompt),None


def certificate(row,obs,prompt,following):
    from .staged_replay import details,payment_following,response_plan,separate_committed_triggers
    prepared,error=prepare(row,obs,prompt)
    if error:return dict(complete=False,reason=error)
    virtual_row,virtual,virtual_prompt=prepared
    origin=virtual_row['_staged_input']['source'];source=None;previous=row['game_state_id'];commit=False
    for state in following:
        if state.get('prevGameStateId')!=previous:return dict(complete=False,reason='broken_announcement_state_chain')
        previous=state['gameStateId']
        for a in state.get('annotations',[]):
            if a.get('type')==['AnnotationType_ObjectIdChanged'] and details(a).get('orig_id')==[origin]:
                new=details(a).get('new_id',[])
                if source is not None or len(new)!=1:return dict(complete=False,reason='ambiguous_announcement_identity')
                source=new[0]
            if (a.get('type')==['AnnotationType_UserActionTaken'] and a.get('affectedIds')==[source]
                    and details(a).get('actionType')==[1] and a.get('affectorId')==row['seat']):commit=True
        if commit:break
    if not commit:return dict(complete=False,reason='announcement_continues_after_response')
    state,error=payment_following(row,source,following)
    if error:return dict(complete=False,reason=error)
    state,error=separate_committed_triggers(obs,state,source)
    if error:return dict(complete=False,reason=error)
    def fail(reason):return dict(complete=False,reason=reason)
    old=next(o for o in obs['gameObjects'] if o['instanceId']==origin)
    stack=next(z for z in obs['zones'] if z['type']=='ZoneType_Stack')
    hand=next(z for z in obs['zones'] if z['zoneId']==old['zoneId'])
    changed={o['instanceId']:o for o in state['gameObjects']}
    if source not in changed or changed[source].get('zoneId')!=stack['zoneId']:return fail('announcement_stack_object_missing')
    def properties(o):
        value={k:v for k,v in o.items() if k not in ('instanceId','zoneId','visibility','viewers','uniqueAbilities') and not k.startswith('_')}
        if 'uniqueAbilities' in o:value['ability_groups']=sorted(a.get('grpId',0) for a in o['uniqueAbilities'])
        return value
    if properties(old)!=properties(changed[source]):return fail('announcement_characteristics_changed')
    if origin in changed and (properties(old)!=properties(changed[origin]) or not any(z['zoneId']==changed[origin].get('zoneId') and z['type']=='ZoneType_Limbo' for z in obs['zones'])):
        return fail('announcement_shadow_changed')
    state['gameObjects']=[o for o in state['gameObjects'] if o['instanceId'] not in (origin,source)]
    counts={'identity':0,'transfer':0};events=[]
    for a in state['annotations']:
        d=details(a)
        if a.get('type')==['AnnotationType_ObjectIdChanged'] and d.get('orig_id')==[origin] and d.get('new_id')==[source]:
            counts['identity']+=1;continue
        if a.get('type')==['AnnotationType_ZoneTransfer'] and a.get('affectedIds')==[source] and d.get('zone_src')==[hand['zoneId']] and d.get('zone_dest')==[stack['zoneId']]:
            category=next((v.get('valueString') for v in a.get('details',[]) if v['key']=='category'),None)
            if category!=['CastSpell']:return fail('announcement_transfer_not_cast')
            counts['transfer']+=1;continue
        a=deepcopy(a)
        if a.get('affectorId')==source:a['affectorId']=origin
        if 'affectedIds' in a:a['affectedIds']=[origin if i==source else i for i in a['affectedIds']]
        events.append(a)
    if counts!={'identity':1,'transfer':1}:return fail('announcement_transfer_unwitnessed')
    state['annotations']=events
    # Verify the announcement's three zone changes, then remove only those
    # changes from the certificate view. No post-state is used as an input.
    normalized=[]
    for zone in state['zones']:
        before=next((z for z in obs['zones'] if z['zoneId']==zone['zoneId']),None)
        if before is None:return fail('announcement_unknown_zone')
        before_ids=before.get('objectInstanceIds',[]);after_ids=zone.get('objectInstanceIds',[])
        expected=None
        revealed=(zone.get('type')=='ZoneType_Revealed' and zone.get('ownerSeatId')==row['seat']
            and any(a.get('type')==['AnnotationType_InstanceRevealedToOpponent'] and a.get('affectorId')==origin
                    and a.get('affectedIds')==[origin] for a in obs.get('persistentAnnotations',[])))
        if zone['zoneId']==hand['zoneId'] or revealed:
            known=[i for i in before_ids if i!=origin]
            if origin in after_ids or len(after_ids)!=before.get('objectCount',len(before_ids))-1 or [i for i in after_ids if i in known]!=known:
                return fail('announcement_zone_changed')
            expected=after_ids
        elif zone['zoneId']==stack['zoneId']:
            if after_ids.count(source)!=1 or [i for i in after_ids if i!=source]!=before_ids:return fail('announcement_stack_changed')
            expected=after_ids
        elif zone.get('type')=='ZoneType_Limbo':
            # Native extraction omits hidden tombstone IDs from Limbo while
            # retaining its true count. Require every represented ID and the
            # exact count delta; hidden tombstones never enter model inputs.
            if (after_ids.count(origin)!=1 or len(after_ids)!=before.get('objectCount',len(before_ids))+1
                    or [i for i in after_ids if i in before_ids]!=before_ids):return fail('announcement_limbo_changed')
            expected=after_ids
        if expected is not None:
            if after_ids!=expected:return fail('announcement_zone_changed')
            rest=lambda z:{k:v for k,v in z.items() if k not in ('objectInstanceIds','objectCount','viewers')}
            if rest(zone)!=rest(before) or zone.get('objectCount',len(after_ids))!=len(after_ids):return fail('announcement_zone_metadata_changed')
            normalized.append(deepcopy(next(z for z in virtual['zones'] if z['zoneId']==zone['zoneId'])))
        else:normalized.append(zone)
    state['zones']=normalized
    persistent=[]
    for a in state['persistentAnnotations']:
        if a.get('type')==['AnnotationType_EnteredZoneThisTurn'] and a.get('affectorId')==stack['zoneId'] and a.get('affectedIds')==[source]:continue
        a=deepcopy(a)
        if a.get('affectorId')==source:a['affectorId']=origin
        if 'affectedIds' in a:a['affectedIds']=[origin if i==source else i for i in a['affectedIds']]
        persistent.append(a)
    state['persistentAnnotations']=persistent
    result=response_plan(virtual_row,virtual,virtual_prompt,[state])
    if result['complete']:
        result.update(reason='verified_embedded_cast_payment',following_state_ids=state['_state_ids'],
                      certificate_kind='announcement_zone_transfer_then_mana_transition')
    # This ID is solely a certificate, never an input to projection.
    result['recorded_stack_id']=source
    return result


def annotate(doc,states):
    for row in doc['responses']:
        row.pop('_staged_announcement',None);row.pop('_staged_embedded',None)
    for index,row in enumerate(doc['responses']):
        actions=row.get('response',{}).get('performActionResp',{}).get('actions',[]) if row.get('response') else []
        announced=[a for a in actions if a.get('actionType','').startswith('ActionType_Cast') or a.get('actionType')=='ActionType_Activate']
        if not announced:continue
        stop=doc['responses'][index+1]['block_index'] if index+1<len(doc['responses']) else float('inf')
        obs=doc['observations'][row['observation']];prompt={} if row['prompt'] is None else doc['prompts'][row['prompt']]
        result=certificate(row,obs,prompt,[s for b,s in states if row['block_index']<b<stop])
        row['_staged_announcement']=dict(version=1,complete=result['complete'],reason=result['reason'],
            embedded_payment=any(bool(a.get('autoTapSolution',{}).get('autoTapActions')) for a in announced))
        if result['complete']:row['_staged_embedded']=result


def expand(projector):
    from .arena_hartford_native import Projector
    record=projector.row.get('_staged_announcement')
    if not record:return
    projector.staged_detail=(record['reason'] if record['complete'] else 'staged_announcement_partial:'+record['reason'])
    if not projector.row.get('_staged_embedded'):return
    prepared,error=prepare(projector.row,projector.observation,projector.prompt)
    if error:return
    row,obs,prompt=prepared;row['_staged_payment']=projector.row['_staged_embedded']
    result=Projector(projector.mapping).convert(row,obs,prompt)
    if result.status!='projected' or result.detail!='staged_complete':
        projector.staged_detail='staged_announcement_partial:'+result.detail;return
    projector.atoms.extend(result.decisions);projector.staged_detail='staged_embedded_complete'
