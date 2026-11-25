"""Resolution payments are separate from already completed casting attempts."""
from collections import Counter
from . import staged_floating


def plan(row,obs,prompt,following):
    from .staged_replay import VERSION,details,vector,mana_recipe,mana_readiness,PAID_COLORS,offered_observation
    from .staged_declarations import compatible
    causal=row['_staged_input'];source=causal['source'];resolver=causal['resolving'];cost=causal['cost']
    result=dict(version=VERSION,complete=False,first=None,reason=None,cost=cost,source=source)
    def fail(reason):return dict(result,reason=reason)
    req=prompt['payCostsReq'];solutions=req.get('autoTapActionsReq',{}).get('autoTapSolutions',[])
    body=row['response'].get('performAutoTapActionsResp',{})
    chosen=body.get('autoTapSolutionIndex',body.get('solutionIndex',0))
    if type(chosen) is not int or not 0<=chosen<len(solutions):return fail('missing_autotap_solution')
    actions,floating=staged_floating.split(solutions[chosen].get('autoTapActions',[]))
    if not actions and not floating:return fail('empty_autotap_solution')
    annotations=[];seen={};previous=row['game_state_id'];state_ids=[];complete=False
    for state in following:
        if state.get('prevGameStateId')!=previous:return fail('broken_resolution_state_chain')
        previous=state['gameStateId'];state_ids.append(previous)
        for event in state.get('annotations',[]):
            if event['id'] in seen:
                if seen[event['id']]!=event:return fail('conflicting_payment_event')
                continue
            seen[event['id']]=event;annotations.append(event)
        complete=any('AnnotationType_ResolutionComplete' in a.get('type',[]) and a.get('affectedIds')==[resolver] for a in state.get('annotations',[]))
        if complete:break
    created={i:a.get('affectorId') for a in annotations if 'AnnotationType_AbilityInstanceCreated' in a.get('type',[]) for i in a.get('affectedIds',[])}
    sequence=[]
    for a in annotations:
        if 'AnnotationType_UserActionTaken' not in a.get('type',[]) or details(a).get('actionType')!=[4]:continue
        group=details(a).get('abilityGrpId',[])
        matches=[i for i,item in enumerate(actions) if len(group)==1 and item.get('abilityGrpId')==group[0]
                 and any(created.get(child)==item.get('instanceId') for child in a.get('affectedIds',[]))]
        if len(matches)==1:sequence.append(matches[0])
    if sequence:result['first']=sequence[0]
    if not complete:return fail('resolution_completion_unwitnessed')
    if row.get('server_rejected') or row.get('server_rewound'):return fail('rejected_or_rewound')
    if not row.get('quality',{}).get('state_id_matches'):return fail('missing_requested_state')
    if sorted(sequence)!=list(range(len(actions))):return fail('unverified_execution_order')
    ids=[a.get('instanceId') for a in actions]
    if len(set(ids))!=len(ids):return fail('reused_mana_source')
    offers=req.get('paymentActions',{}).get('actions',[])
    if (not offers and actions) or any(a.get('actionType')!='ActionType_Activate_Mana' or mana_readiness(a.get('abilityGrpId')) is None for a in offers):return fail('unmodeled_payment_menu')
    recipes=[mana_recipe(a.get('abilityGrpId')) for a in actions]
    if any(r is None or r!={'tap':True,'life':0} for r in recipes):return fail('unmodeled_resolution_mana_transition')
    obs=offered_observation(obs,prompt,row['seat']);objects={o['instanceId']:o for o in obs.get('gameObjects',[])}
    if any(i not in objects or objects[i].get('isTapped') for i in ids):return fail('source_state_unavailable')
    player=next((p for p in obs.get('players',[]) if p['systemSeatNumber']==row['seat']),None)
    if player is None:return fail('missing_player_state')
    if any(m.get('specs') for m in player.get('manaPool',[])):return fail('restricted_initial_mana')
    try:initial=vector(player.get('manaPool',[]));production=[vector(a.get('manaPaymentOption',{}).get('mana',[])) for a in actions]
    except ValueError:return fail('unknown_production')
    if any(not sum(p) for p in production):return fail('nonproductive_mana_action')
    if any(s.get('type')!='ManaSpecType_Predictive' for a in actions for m in a.get('manaPaymentOption',{}).get('mana',[]) for s in m.get('specs',[])):return fail('restricted_production')
    paid_events=[(i,a) for i,a in enumerate(annotations) if 'AnnotationType_ManaPaid' in a.get('type',[]) and a.get('affectedIds')==[source]]
    if not paid_events:return fail('missing_resolution_payment')
    prefix=annotations[:paid_events[-1][0]+1];taps=[];paid=[0]*6
    pool_spend,removed_packets,error=staged_floating.verify(floating,player,prefix,source,obs)
    if error:return fail(error)
    allowed={'AnnotationType_AbilityInstanceCreated','AnnotationType_AbilityInstanceDeleted','AnnotationType_TappedUntappedPermanent','AnnotationType_ManaPaid','AnnotationType_UserActionTaken'}
    for event in prefix:
        if set(event.get('type',[]))-allowed:return fail('other_resolution_prefix_effects')
        if 'AnnotationType_UserActionTaken' in event.get('type',[]):
            if details(event).get('actionType')!=[4] or any(created.get(i) not in ids for i in event.get('affectedIds',[])):return fail('other_resolution_prefix_effects')
        if 'AnnotationType_AbilityInstanceCreated' in event.get('type',[]) and event.get('affectorId') not in ids:return fail('other_resolution_prefix_effects')
        if 'AnnotationType_AbilityInstanceDeleted' in event.get('type',[]) and any(created.get(i) not in ids and i not in removed_packets for i in event.get('affectedIds',[])):return fail('other_resolution_prefix_effects')
        if 'AnnotationType_TappedUntappedPermanent' in event.get('type',[]):
            source_id=created.get(event.get('affectorId'))
            if event.get('affectedIds')!=[source_id] or source_id not in ids or details(event).get('tapped')!=[1]:return fail('different_resolution_taps')
            taps.append(source_id)
        if 'AnnotationType_ManaPaid' in event.get('type',[]):
            d=details(event);color=d.get('color',[]);count=d.get('count',[1])
            if event.get('affectedIds')!=[source] or len(color)!=1 or color[0] not in PAID_COLORS or len(count)!=1 or count[0]<1:return fail('different_payment_recipient')
            paid[PAID_COLORS[color[0]]]+=count[0]
    if Counter(taps)!=Counter(ids):return fail('different_resolution_taps')
    available=[initial[i]+sum(p[i] for p in production) for i in range(6)]
    if any(p>a for p,a in zip(paid,available,strict=True)):return fail('production_payment_mismatch')
    if not compatible(cost,paid):return fail('unverified_payment_amount')
    if pool_spend:result['floating_payment']=pool_spend
    return dict(result,complete=True,reason='verified_resolution_payment_prefix',execution_order=sequence,
                effects=[dict(r,treasure=False) for r in recipes],production=production,payment=paid,
                following_state_id=previous,following_state_ids=state_ids,certificate_kind='events_before_resolution_payment_commit')
