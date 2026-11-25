"""Deterministic expansion of recorded Arena payments, without generated play.

The response supplies labels. Earlier server offers supply candidates. Following
events certify effects only; they are never copied into an earlier observation.
Unrecoverable suffixes stay explicit rather than becoming guessed board states.
"""
from collections import Counter
from copy import deepcopy
import gzip
import json
import re

from .arena_native import blocks
from .arena_state import ability_identity, metadata
from .action_semantics import ability_metadata
from .action_semantics import normalize_ability_text
from . import runtime_227 as contract
from . import payment_domains
from . import mana_provenance
from . import staged_declarations
from . import staged_floating

VERSION='arena-recorded-payment-expansion-v2'
COLORS=('White','Blue','Black','Red','Green','Colorless')
PAID_COLORS={1:0,2:1,3:2,4:3,5:4,12:5}
SAFE_ANNOTATIONS={'AnnotationType_AbilityInstanceCreated','AnnotationType_AbilityInstanceDeleted',
    'AnnotationType_TappedUntappedPermanent','AnnotationType_ManaPaid','AnnotationType_UserActionTaken'}


def vector(units):
    out=[0]*6
    for unit in units:
        color=unit.get('color','').removeprefix('ManaColor_')
        if color not in COLORS or type(unit.get('count')) is not int or unit['count']<0:
            raise ValueError('unknown_mana_production')
        out[COLORS.index(color)]+=unit['count']
    return out


def cost_request(req):
    # Identity is independent of the cost grammar. Never erase a known source
    # just because its hybrid/Phyrexian payment still needs a declaration.
    rows=req.get('manaCost',[])
    sources={r.get('objectId') for r in rows}
    source=next(iter(sources)) if len(sources)==1 and None not in sources else None
    values=[0]*7
    for row in rows:
        names=row.get('color',[])
        if len(names)!=1 or type(row.get('count')) is not int or row['count']<0:return None,source
        color=names[0].removeprefix('ManaColor_')
        if color not in (*COLORS,'Generic'):return None,source
        values[(*COLORS,'Generic').index(color)]+=row['count']
    if not rows or source is None:return None,source
    return dict(colored=values[:6],generic=values[6]),source


def payment_menu(available,cost):
    if cost is None or any(type(x) is not int or x<0 for x in available):return [],False
    return payment_domains.menu(dict(required=cost['colored'],generic=cost['generic'],available=available))


def pure_metadata_update(obs,state):
    """UI predictions and identical persistent records do not mutate rules state.

    A deletion of an unrepresented ID changes no represented input fact. A
    represented semantic record may only be refreshed with identical contents.
    """
    before={a['id']:a for a in obs.get('persistentAnnotations',[])}
    deleted=state.get('diffDeletedPersistentAnnotationIds',[])
    additions=state.get('persistentAnnotations',[])
    ui={'AnnotationType_PredictedDirectDamage'}
    def semantic(a):return {k:v for k,v in a.items() if k!='id'}
    remaining=[a for a in additions if not set(a.get('type',[]))<=ui]
    for identifier in deleted:
        old=before.get(identifier)
        if old is None:continue  # No represented input fact exists for this opaque deletion.
        if set(old.get('type',[]))<=ui:continue
        same=next((i for i,a in enumerate(remaining) if semantic(a)==semantic(old)),None)
        if same is None:return False
        remaining.pop(same)
    return all(a.get('id') in before and semantic(a)==semantic(before[a['id']]) for a in remaining)


def unchanged_zones(obs,state):
    before={z['zoneId']:z for z in obs.get('zones',[])}
    for zone in state.get('zones',[]):
        # Arena's temporary mana abilities occupy Pending; their empty final
        # container is not a stack or battlefield state change.
        if zone.get('type')=='ZoneType_Pending' and not zone.get('objectInstanceIds') and not zone.get('objectCount'):continue
        previous=before.get(zone['zoneId'])
        if previous is None:return False
        def normalized(z):
            z=dict(z)
            if 'objectInstanceIds' in z:z.setdefault('objectCount',len(z['objectInstanceIds']))
            return z
        if normalized(zone)!=normalized(previous):return False
    return True


def pure_tap(group):
    if group in (1001,1002,1003,1004,1005,1152):return True
    text=normalize_ability_text(metadata()['abilities'].get(str(group),''))
    parts=text.split('activate only if')
    if len(parts)>2:return False
    if len(parts)==2:
        # Only control-of-land conditions commute with every verified prefix.
        if not re.fullmatch(r' you control (?:a |an )?(?:plains|island|swamp|mountain|forest)(?: or (?:a |an )?(?:plains|island|swamp|mountain|forest))?\.',parts[1]):
            return False
    return bool(re.fullmatch(r'\{t\}: add (?:(?:\{[wubrgc]\})+(?:, | or | and )?)+\. ?',parts[0]))


def mana_readiness(group):
    if pure_tap(group):return dict(tap=True,life=0)
    text=normalize_ability_text(metadata()['abilities'].get(str(group),''))
    # These offered color choices stay available after unrelated taps and life
    # payments. Spending the restricted mana still needs a separate recipe.
    if group in (99835,1495,189003,192871,2374,169791):
        return dict(tap=True,life=0,menu_only=True)
    if ':' not in text:return None
    cost,effect=text.split(':',1)
    # Only constant production and guards unchanged by these tap/life prefixes.
    # Variable production and dynamic guards need recomputation, not stale offers.
    if not re.fullmatch(r'\{t\}(?:, pay \d+ life|, sacrifice ~|, tap an untapped permanent you control)?',cost):return None
    effect=effect.strip()
    parts=effect.split(' activate only if ')
    if len(parts)>2:return None
    if len(parts)==2 and parts[1]!='~ entered this turn or if you control a basic land.':return None
    production=parts[0].split(' spend this mana only ')
    if len(production)>2:return None
    if len(production)==2 and production[1] not in ('to cast an instant or sorcery spell.','to cast instant and sorcery spells.','to cast an artifact spell.','to activate abilities.'):return None
    if not re.fullmatch(r'add (?:one mana of any color|(?:(?:\{[wubrgc]\})+(?:, | or | and )?)+)\.',production[0]):return None
    life=re.search(r'pay (\d+) life',cost)
    result=dict(tap=True,life=int(life[1]) if life else 0)
    if cost!='{t}' and production[0]=='add one mana of any color.':result['late_choice']=True
    return result


def mana_recipe(group):
    if pure_tap(group):return dict(tap=True,life=0)
    text=normalize_ability_text(metadata()['abilities'].get(str(group),''))
    # Each recipe describes effects, not replay eligibility. Unrecognized rule
    # programs remain explicit until their state transition has been implemented.
    ready=mana_readiness(group)
    if not ready or ready.get('menu_only'):return None
    cost=text.split(':',1)[0]
    result=dict(tap=True,life=ready['life'])
    if 'sacrifice ~' in cost:result['sacrifice']=True
    if 'tap an untapped permanent you control' in cost:result['additional_tap']=True
    restrictions={'to cast an instant or sorcery spell.':'InstantSorcery','to cast instant and sorcery spells.':'InstantSorcery',
                  'to cast an artifact spell.':'ArtifactSpell','to activate abilities.':'AbilityActivation'}
    if ' spend this mana only ' in text:result['restriction']=restrictions[text.split(' spend this mana only ')[1]]
    return result


def static_mana_options(group):
    color = {1001:0,1002:1,1003:2,1004:3,1005:4,1152:5}.get(group)
    if color is not None:
        return [dict(mana=[dict(color='ManaColor_'+COLORS[color],count=1)])]
    if mana_recipe(group) != dict(tap=True,life=0):
        return None
    text = normalize_ability_text(metadata()['abilities'].get(str(group),''))
    if text == '{t}: add one mana of any color.':
        values = [[i] for i in range(5)]
    else:
        effect = re.fullmatch(r'\{t\}: add ((?:\{[wubrgc]\})+)\.',text)
        if effect is None:
            return None
        values = [['wubrgc'.index(c) for c in re.findall(r'\{([wubrgc])\}',effect[1])]]
    return [dict(mana=[dict(color='ManaColor_'+COLORS[i],count=v) for i,v in sorted(Counter(option).items())])
            for option in values]


def intrinsic_shortcut(projector,item):
    obj=projector.by_native.get(item.get('instanceId'),{})
    color={1001:0,1002:1,1003:2,1004:3,1005:4,1152:5}.get(item.get('abilityGrpId'))
    if color is None:return False
    if color<5 and 'SubType_'+('Plains','Island','Swamp','Mountain','Forest')[color] in obj.get('subtypes',[]):return True
    name=projector.mapping.get(obj.get('grpId'))
    recipe=ability_metadata()['intrinsic_sources'].get(name,{})
    return recipe.get('mana_color')==color


def offered_observation(observation,prompt,seat):
    """Recover only facts in the current offer, never the chosen solution.

    An offered tap activation witnesses an untapped controlled battlefield
    source. Its grpId is a visible identity. Other properties remain unknown.
    """
    objects={o['instanceId'] for o in observation.get('gameObjects',[])}
    extra=[]
    for offer in prompt.get('payCostsReq',{}).get('paymentActions',{}).get('actions',[]):
        identifier=offer.get('instanceId');ready=mana_readiness(offer.get('abilityGrpId'))
        if identifier in objects or identifier is None or offer.get('actionType')!='ActionType_Activate_Mana' or not ready or not ready['tap']:continue
        obj=dict(instanceId=identifier,controllerSeatId=seat,isTapped=False,
                 _native_zone='Battlefield',_staged_from_offer=True)
        if offer.get('grpId'):obj['grpId']=offer['grpId']
        zone=next((z for z in observation.get('zones',[]) if z.get('type')=='ZoneType_Battlefield'),None)
        if zone is not None:obj['zoneId']=zone['zoneId']
        objects.add(identifier);extra.append(obj)
    if not extra:return observation
    return dict(observation,stateComplete=False,gameObjects=[*observation.get('gameObjects',[]),*extra])


def details(annotation):
    return {d['key']:d.get('valueInt32',[]) for d in annotation.get('details',[])}


def payment_following(row,source,following):
    """Consume the contiguous server chain through this attempt's commit only."""
    if not following:return None,'missing_immediate_state'
    previous=row.get('game_state_id');annotations=[];seen={};deleted=set();removed=set()
    fields={'gameObjects':{},'players':{},'zones':{},'persistentAnnotations':{}}
    keys=dict(gameObjects='instanceId',players='systemSeatNumber',zones='zoneId',persistentAnnotations='id')
    state_ids=[]
    for state in following:
        if state.get('prevGameStateId')!=previous:
            return None,'missing_immediate_state' if not state_ids else 'broken_payment_state_chain'
        previous=state['gameStateId'];state_ids.append(previous)
        for identifier in state.get('diffDeletedInstanceIds',[]):
            fields['gameObjects'].pop(identifier,None);deleted.add(identifier)
        for identifier in state.get('diffDeletedPersistentAnnotationIds',[]):
            fields['persistentAnnotations'].pop(identifier,None);removed.add(identifier)
        for field,items in fields.items():
            for item in state.get(field,[]):items[item[keys[field]]]=item
        for annotation in state.get('annotations',[]):
            identifier=annotation.get('id')
            if identifier is not None and identifier in seen:
                if seen[identifier]!=annotation:return None,'conflicting_payment_event'
                continue
            if identifier is not None:seen[identifier]=annotation
            annotations.append(annotation)
        if any('AnnotationType_UserActionTaken' in a.get('type',[]) and a.get('affectedIds')==[source]
               and details(a).get('actionType') in ([1],[2]) for a in state.get('annotations',[])):
            break
    result={k:list(v.values()) for k,v in fields.items()}
    result.update(gameStateId=previous,prevGameStateId=row.get('game_state_id'),annotations=annotations,
                  diffDeletedInstanceIds=sorted(deleted),diffDeletedPersistentAnnotationIds=sorted(removed),
                  _state_ids=state_ids)
    return result,None


def separate_committed_triggers(obs,state,source):
    """A cast's newly queued triggers do not exist before its final payment."""
    annotations=state['annotations']
    commit=next((i for i,a in enumerate(annotations) if 'AnnotationType_UserActionTaken' in a.get('type',[])
                 and a.get('affectedIds')==[source] and details(a).get('actionType') in ([1],[2])),None)
    if commit is None:return state,None
    tail=annotations[commit+1:]
    queued={i for a in tail if a.get('type')==['AnnotationType_AbilityInstanceCreated'] for i in a.get('affectedIds',[])}
    if not queued:return state,None
    changed={o['instanceId']:o for o in state.get('gameObjects',[])}
    if any(changed.get(i,{}).get('type')!='GameObjectType_Ability' for i in queued):return None,'unverified_committed_trigger'
    allowed={'AnnotationType_AbilityInstanceCreated','AnnotationType_PlayerSelectingTargets'}
    if any(not set(a.get('type',[]))<=allowed or not set(a.get('affectedIds',[]))<=queued for a in tail):return None,'other_completion_events'
    result=deepcopy(state);result['annotations']=annotations[:commit+1]
    result['gameObjects']=[o for o in state.get('gameObjects',[]) if o['instanceId'] not in queued]
    for zone in result.get('zones',[]):
        ids=zone.get('objectInstanceIds')
        if ids is None or not queued&set(ids):continue
        if zone.get('type') not in ('ZoneType_Pending','ZoneType_Stack'):return None,'unverified_committed_trigger_zone'
        zone['objectInstanceIds']=[i for i in ids if i not in queued]
        if 'objectCount' in zone:zone['objectCount']-=len(set(ids)&queued)
    result['persistentAnnotations']=[a for a in state.get('persistentAnnotations',[]) if not (
        a.get('affectorId') in queued or bool(a.get('affectedIds')) and set(a['affectedIds'])<=queued)]
    return result,None


def committed_payment_metadata(obs,state,source):
    """Paid-color records certify the committed cast, not earlier mana inputs."""
    annotations=state['annotations']
    if not any('AnnotationType_UserActionTaken' in a.get('type',[]) and a.get('affectedIds')==[source]
               and details(a).get('actionType') in ([1],[2]) for a in annotations):return state,None
    paid=[]
    for a in annotations:
        if 'AnnotationType_ManaPaid' in a.get('type',[]) and a.get('affectedIds')==[source]:
            d=details(a);color=d.get('color',[]);count=d.get('count',[1])
            if len(color)!=1 or len(count)!=1 or count[0]<1:return None,'unknown_paid_mana'
            paid.extend(color*count[0])
    prior={a['id'] for a in obs.get('persistentAnnotations',[])};kept=[]
    for a in state.get('persistentAnnotations',[]):
        names=[v for d in a.get('details',[]) if d['key']=='AbilityWordName' for v in d.get('valueString',[])]
        if (a.get('type')==['AnnotationType_AbilityWordActive'] and a.get('affectorId')==source
                and a.get('affectedIds')==[source] and a['id'] not in prior
                and names in (['ManaPaymentCondition'],['ColorsSpentToCast'])):
            colors=details(a).get('colors',[])
            valid=Counter(colors)==Counter(paid) if names==['ManaPaymentCondition'] else set(colors)==set(paid)
            if not valid:return None,'committed_color_metadata_mismatch'
            continue
        kept.append(a)
    return dict(state,persistentAnnotations=kept),None


def terminal_sacrifice_ability(group):
    text=normalize_ability_text(metadata()['abilities'].get(str(group),''))
    return bool(re.fullmatch(r'(?:\{(?:\d+|[wubrgc])\})+(?:, \{t\})?, sacrifice ~',text.split(':',1)[0]))


def terminal_sacrifice(obs,source):
    pending=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==source),{})
    if pending.get('type')!='GameObjectType_Ability' or not pending.get('parentId'):return None
    # Only automatic sacrifice of the activation's own source. Arbitrary
    # materials and ordered costs require their actual selection decisions.
    if terminal_sacrifice_ability(pending.get('grpId')):return pending['parentId']
    return None


def sacrifice_certificate(obs,state,actions,recipes,source):
    """Verify source departures and separate queued triggers from payment state.

    Normalization is only for checking the remaining unchanged fields. Rendering
    applies the actual graveyard transition, and retains the original evidence.
    """
    sacrificed=[a['instanceId'] for a,r in zip(actions,recipes,strict=True) if r.get('sacrifice')]
    terminal=terminal_sacrifice(obs,source)
    if terminal is not None:sacrificed.append(terminal)
    if not sacrificed:return state,None
    annotations=state['annotations'];objects={o['instanceId']:o for o in obs.get('gameObjects',[])}
    zones={z['zoneId']:z for z in obs.get('zones',[])}
    created={i:a.get('affectorId') for a in annotations if 'AnnotationType_AbilityInstanceCreated' in a.get('type',[]) for i in a.get('affectedIds',[])}
    origins=dict(created)
    if terminal is not None:origins[source]=terminal
    moved={};allowed=set()
    for old in sacrificed:
        changes=[a for a in annotations if 'AnnotationType_ObjectIdChanged' in a.get('type',[])
                 and details(a).get('orig_id')==[old] and origins.get(a.get('affectorId'))==old]
        if len(changes)!=1 or len(details(changes[0]).get('new_id',[]))!=1:return None,'sacrifice_identity_unverified'
        new=details(changes[0])['new_id'][0]
        transfers=[a for a in annotations if 'AnnotationType_ZoneTransfer' in a.get('type',[])
                   and a.get('affectedIds')==[new] and a.get('affectorId')==changes[0].get('affectorId')]
        if len(transfers)!=1:return None,'sacrifice_departure_unverified'
        transfer=transfers[0];d=details(transfer)
        categories=[v for a in transfer.get('details',[]) if a['key']=='category' for v in a.get('valueString',[])]
        if (categories!=['Sacrifice'] or len(d.get('zone_src',[]))!=1 or len(d.get('zone_dest',[]))!=1
                or zones.get(d['zone_src'][0],{}).get('type')!='ZoneType_Battlefield'
                or zones.get(d['zone_dest'][0],{}).get('type')!='ZoneType_Graveyard'):
            return None,'sacrifice_destination_unverified'
        moved[old]=(new,d['zone_src'][0],d['zone_dest'][0]);allowed.update((changes[0]['id'],transfer['id']))
        if old==terminal:
            position=annotations.index(changes[0])
            if any(i>=position and 'AnnotationType_UserActionTaken' in a.get('type',[]) and details(a).get('actionType')==[4] for i,a in enumerate(annotations)):
                return None,'terminal_sacrifice_before_mana'
    old_ids=set(moved);new_ids={v[0] for v in moved.values()};departed=old_ids|new_ids
    deleted=set(state.get('diffDeletedInstanceIds',[]))
    changed={o['instanceId']:o for o in state.get('gameObjects',[])}
    commit=next((i for i,a in enumerate(annotations) if 'AnnotationType_UserActionTaken' in a.get('type',[])
                 and a.get('affectedIds')==[source] and details(a).get('actionType') in ([1],[2])),None)
    if commit is None:return None,'missing_attempt_completion'
    for old,(new,_,destination) in moved.items():
        token=objects[old].get('type')=='GameObjectType_Token'
        removed=[(i,a) for i,a in enumerate(annotations) if 'AnnotationType_TokenDeleted' in a.get('type',[]) and a.get('affectedIds')==[new]]
        if token:
            if len(removed)!=1 or removed[0][0]<=commit or new not in deleted:return None,'token_cleanup_unverified'
            allowed.add(removed[0][1]['id'])
        elif changed.get(new,{}).get('zoneId')!=destination:return None,'sacrifice_destination_unverified'
        if old in changed and zones.get(changed[old].get('zoneId'),{}).get('type')!='ZoneType_Limbo':return None,'sacrifice_incarnation_unverified'
    payment_sources={a['instanceId'] for a in actions}
    queued={i for i,parent in created.items() if parent not in payment_sources and i not in deleted}
    if any(changed.get(i,{}).get('type')!='GameObjectType_Ability' for i in queued):return None,'unverified_payment_trigger'
    for i,a in enumerate(annotations):
        if 'AnnotationType_PlayerSelectingTargets' in a.get('type',[]) and i>commit and set(a.get('affectedIds',[]))<=queued:allowed.add(a['id'])
    result=deepcopy(state)
    result['annotations']=[a for a in annotations if a.get('id') not in allowed]
    result['diffDeletedInstanceIds']=sorted(deleted-new_ids)
    result['gameObjects']=[o for o in state.get('gameObjects',[]) if o['instanceId'] not in departed|queued]
    result['gameObjects'] += [dict(objects[i],isTapped=True) for i in old_ids if i!=terminal]
    kept=[]
    for zone in state.get('zones',[]):
        if zone.get('type')=='ZoneType_Pending' and not zone.get('objectInstanceIds'):continue
        before=zones.get(zone['zoneId'])
        if before is None:return None,'sacrifice_zone_unobserved'
        original=before.get('objectInstanceIds',[]);actual=zone.get('objectInstanceIds',[])
        if zone.get('type')=='ZoneType_Limbo':
            # The native archive redacts some historical, dead incarnations.
            # A full server refresh can list them again without a live change.
            if (not set(original)<=set(actual) or len(actual)!=before.get('objectCount',len(original))+len(old_ids-set(original))):return None,'other_zone_changes'
            kept.append(before);continue
        if set(actual)-departed-queued!=set(original)-old_ids:return None,'other_zone_changes'
        if zone.get('type')=='ZoneType_Stack' and [i for i in actual if i not in queued]!=original:return None,'stack_order_changed'
        rest=lambda z:{k:v for k,v in z.items() if k not in ('objectInstanceIds','objectCount')}
        if rest(zone)!=rest(before):return None,'other_zone_changes'
        if zone.get('objectCount',len(actual))!=len(actual) or before.get('objectCount',len(original))!=len(original):return None,'sacrifice_zone_unobserved'
        kept.append(before)
    result['zones']=kept
    # Entered-zone/trigger-origin records only describe the proven departures
    # and queued abilities; they are not applied to an earlier observation.
    persistent=[];prior={a['id']:a for a in obs.get('persistentAnnotations',[])}
    for a in state.get('persistentAnnotations',[]):
        if terminal is not None and a.get('type')==['AnnotationType_LinkInfo'] and a.get('affectorId')==source and a.get('affectedIds')==[terminal] and details(a).get('LinkType')==[2]:continue
        if a.get('type')==['AnnotationType_AbilityWordActive']:
            names=[v for d in a.get('details',[]) if d['key']=='AbilityWordName' for v in d.get('valueString',[])]
            old=prior.get(a['id'])
            if names==['NumberOfPermanentsSacrificedThisTurn'] and old:
                expected=deepcopy(old)
                for d in expected.get('details',[]):
                    if d['key']=='value' and len(d.get('valueInt32',[]))==1:d['valueInt32'][0]+=len(sacrificed)
                if expected==a:persistent.append(old);continue
        if a.get('type')==['AnnotationType_TriggeringObject'] and a.get('affectorId') in queued and set(a.get('affectedIds',[]))<=departed:continue
        if a.get('type')==['AnnotationType_EnteredZoneThisTurn']:
            old=prior.get(a['id'])
            if old and all(a.get(k)==v for k,v in old.items() if k!='affectedIds') and set(a.get('affectedIds',[]))-departed==set(old.get('affectedIds',[]))-departed:
                persistent.append(old);continue
            if not (set(a.get('affectedIds',[]))-departed)&set(objects):continue
        persistent.append(a)
    result['persistentAnnotations']=persistent
    return result,None


def response_plan(row,obs,prompt,following,earlier_payment=False):
    if row.get('_staged_input',{}).get('mode')=='resolution':
        from .staged_resolution import plan
        return plan(row,obs,prompt,following)
    obs=offered_observation(obs,prompt,row['seat'])
    req=prompt.get('payCostsReq',{});solutions=req.get('autoTapActionsReq',{}).get('autoTapSolutions',[])
    body=(row.get('response') or {}).get('performAutoTapActionsResp',{})
    chosen=body.get('autoTapSolutionIndex',body.get('solutionIndex',0))
    cost,source=cost_request(req)
    declared=row.get('_staged_input',{})
    if declared.get('declaration_response') is not None and declared.get('cost') in (staged_declarations.alternatives(req.get('manaCost',[])) or []):
        cost=declared['cost']
    if type(chosen) is not int or not 0<=chosen<len(solutions):return dict(version=VERSION,complete=False,first=None,reason='missing_autotap_solution',cost=cost,source=source)
    actions,floating=staged_floating.split(solutions[chosen].get('autoTapActions',[]))
    result=dict(version=VERSION,complete=False,first=None,reason=None,cost=cost,source=source)
    if not actions and not floating and cost!=dict(colored=[0]*6,generic=0):return dict(result,reason='empty_autotap_solution')
    state,error=payment_following(row,source,following)
    if error:return dict(result,reason=error)
    annotations=state.get('annotations',[])
    created={i:a.get('affectorId') for a in annotations
             if 'AnnotationType_AbilityInstanceCreated' in a.get('type',[]) for i in a.get('affectedIds',[])}
    sequence=[]
    for a in annotations:
        if 'AnnotationType_UserActionTaken' not in a.get('type',[]):continue
        group=details(a).get('abilityGrpId',[])
        if len(group)!=1 or not group[0]:continue
        for identifier in a.get('affectedIds',[]):
            matches=[i for i,x in enumerate(actions) if x.get('instanceId')==created.get(identifier)
                     and x.get('abilityGrpId')==group[0]]
            if len(matches)==1:sequence.append(matches[0])
    if sequence:result['first']=sequence[0]
    else:
        # A material prompt can arrive before the first mana ability commits.
        # Its created child still proves which announcement opened the prompt.
        pending_children={o['instanceId']:o for o in state.get('gameObjects',[])}
        for a in annotations:
            if 'AnnotationType_AbilityInstanceCreated' not in a.get('type',[]):continue
            matches=[i for i,item in enumerate(actions) if item.get('instanceId')==a.get('affectorId')
                     and any(pending_children.get(child,{}).get('grpId')==item.get('abilityGrpId') for child in a.get('affectedIds',[]))]
            if len(matches)==1:result['first']=matches[0];break
    def fail(reason):return dict(result,reason=reason)
    if row.get('server_rejected') or row.get('server_rewound'):return fail('rejected_or_rewound')
    if not row.get('quality',{}).get('state_id_matches',False):return fail('missing_requested_state')
    causal=row.get('_staged_input')
    if not causal or causal.get('cost')!=cost or causal.get('source')!=source:
        return fail('unverified_casting_context')
    from .staged_attempt_inputs import tap_cost
    root=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==source),{})
    if root.get('type')=='GameObjectType_Ability' and tap_cost(root.get('grpId')) and not row.get('_staged_deferred_tap'):
        return fail('unverified_root_tap_timing')
    if req.get('effectCostReq'):return fail('additional_effect_cost')
    if cost is None:return fail('complex_or_missing_locked_cost')
    ids=[a.get('instanceId') for a in actions]
    if len(set(ids))!=len(ids):return fail('reused_mana_source')
    if sorted(sequence)!=list(range(len(actions))):return fail('unverified_execution_order')
    result['execution_order']=sequence
    offers=req.get('paymentActions',{}).get('actions',[])
    if (not offers and actions) or any(a.get('actionType')!='ActionType_Activate_Mana' or mana_readiness(a.get('abilityGrpId')) is None for a in offers):
        return fail('unmodeled_payment_menu')
    recipes=[mana_recipe(a.get('abilityGrpId')) for a in actions]
    if any(r is None for r in recipes):return fail('unmodeled_mana_transition')
    for item,recipe in zip(actions,recipes,strict=True):
        if recipe.get('additional_tap'):
            children={child for child,parent in created.items() if parent==item['instanceId']}
            material=[i for a in annotations if 'AnnotationType_TappedUntappedPermanent' in a.get('type',[])
                      and a.get('affectorId') in children and details(a).get('tapped')==[1]
                      for i in a.get('affectedIds',[]) if i!=item['instanceId']]
            if len(material)!=1:return fail('missing_material_payment')
            recipe['material']=material[0]
    result['effects']=recipes
    objects={o['instanceId']:o for o in obs.get('gameObjects',[])}
    for item,recipe in zip(actions,recipes,strict=True):
        recipe['treasure']='SubType_Treasure' in objects.get(item.get('instanceId'),{}).get('subtypes',[])
    zones={z['zoneId']:z['type'] for z in obs.get('zones',[])}
    pending=objects.get(source,{})
    if any(not mana_provenance.eligible(r.get('restriction','Unrestricted'),pending,pending.get('type')=='GameObjectType_Ability') for r in recipes):return fail('incompatible_mana_restriction')
    if pending.get('type') not in ('GameObjectType_Card','GameObjectType_Ability') or zones.get(pending.get('zoneId'))!='ZoneType_Stack':
        return fail('pending_source_not_on_stack')
    materials=[r['material'] for r in recipes if r.get('additional_tap')]
    spent=ids+materials
    if len(set(spent))!=len(spent):return fail('reused_payment_material')
    if any(i not in objects or objects[i].get('isTapped') for i in spent):return fail('source_state_unavailable')
    state,error=separate_committed_triggers(obs,state,source)
    if error:return fail(error)
    state,error=committed_payment_metadata(obs,state,source)
    if error:return fail(error)
    state,error=sacrifice_certificate(obs,state,actions,recipes,source)
    if error:return fail(error)
    annotations=state['annotations']
    player=next((p for p in obs.get('players',[]) if p.get('systemSeatNumber')==row['seat']),{})
    if not player:return fail('missing_player_state')
    try:initial=vector(player.get('manaPool',[]))
    except ValueError:return fail('unknown_initial_mana')
    if any(m.get('specs') for m in player.get('manaPool',[])):return fail('restricted_initial_mana')
    pool_spend,removed_packets,error=staged_floating.verify(floating,player,annotations,source,obs)
    if error:return fail(error)
    if not unchanged_zones(obs,state) or not pure_metadata_update(obs,state):return fail('other_state_effects')
    life_cost=sum(r['life'] for r in recipes)
    if life_cost and (type(player.get('lifeTotal')) is not int or player['lifeTotal']<life_cost):return fail('unknown_life_payment')
    for updated in state.get('players',[]):
        before=next((p for p in obs.get('players',[]) if p.get('systemSeatNumber')==updated.get('systemSeatNumber')),None)
        if before is None:return fail('other_player_changes')
        expected={k:v for k,v in before.items() if k!='manaPool'}
        if before.get('systemSeatNumber')==row['seat'] and life_cost:expected['lifeTotal']-=life_cost
        if expected!={k:v for k,v in updated.items() if k!='manaPool'}:return fail('other_player_changes')
    if life_cost and not any(p.get('systemSeatNumber')==row['seat'] for p in state.get('players',[])):return fail('missing_life_update')
    safe=SAFE_ANNOTATIONS | ({'AnnotationType_ModifiedLife','AnnotationType_SyntheticEvent'} if life_cost else set())
    if any(set(a.get('type',[]))-safe for a in annotations):return fail('other_annotations')
    witnessed=Counter()
    for annotation in annotations:
        if 'AnnotationType_ModifiedLife' in annotation.get('type',[]):
            amounts=details(annotation).get('life',[])
            if annotation.get('affectedIds')!=[row['seat']] or len(amounts)!=1:return fail('other_life_effects')
            witnessed[created.get(annotation.get('affectorId'))]-=amounts[0]
        if 'AnnotationType_SyntheticEvent' in annotation.get('type',[]) and (annotation.get('affectedIds')!=[row['seat']] or details(annotation).get('type')!=[1]):return fail('other_synthetic_event')
    if dict(witnessed)!=dict((a['instanceId'],r['life']) for a,r in zip(actions,recipes,strict=True) if r['life']):return fail('life_payment_mismatch')
    if not any('AnnotationType_UserActionTaken' in a.get('type',[]) and a.get('affectedIds')==[source]
               and details(a).get('actionType')==([2] if pending.get('type')=='GameObjectType_Ability' else [1]) for a in annotations):return fail('missing_attempt_completion')
    if set(state.get('diffDeletedInstanceIds',[]))-set(created)-removed_packets:return fail('other_deleted_objects')
    changed={o['instanceId']:o for o in state.get('gameObjects',[])}
    if set(changed)!=set(spent) or any(not o.get('isTapped') for o in changed.values()):return fail('different_object_changes')
    def rest(o):return {k:v for k,v in o.items() if k not in ('isTapped','viewers') and not k.startswith('_')}
    for i in spent:
        before=rest(objects[i]);after=rest(changed[i])
        if before.get('type')=='GameObjectType_Token' and 'parentId' not in before:
            # Backfilled token-creator provenance is not a mutation of the
            # token's game properties. Do not inject it into earlier inputs.
            after.pop('parentId',None)
        if objects[i].get('_staged_from_offer'):
            if any(after.get(k)!=v for k,v in before.items()):return fail('other_source_changes')
        elif before!=after:return fail('other_source_changes')
    paid=[0]*6
    for a in annotations:
        if 'AnnotationType_ManaPaid' not in a.get('type',[]):continue
        if a.get('affectedIds')!=[source]:return fail('different_payment_recipient')
        d=details(a);color=d.get('color',[]);amount=d.get('count',[1])
        if len(color)!=1 or color[0] not in PAID_COLORS or len(amount)!=1 or amount[0]<1:return fail('unknown_paid_mana')
        paid[PAID_COLORS[color[0]]]+=amount[0]
    try:production=[vector(a.get('manaPaymentOption',{}).get('mana',[])) for a in actions]
    except ValueError:return fail('unknown_production')
    if any(sum(p)==0 for p in production):return fail('nonproductive_mana_action')
    if any(any(s.get('type') not in ({'ManaSpecType_Predictive'}|({'ManaSpecType_FromTreasure'} if recipe['treasure'] else set())|({'ManaSpecType_Restricted'} if recipe.get('restriction') else set())) for s in m.get('specs',[]))
           for a,recipe in zip(actions,recipes,strict=True) for m in a.get('manaPaymentOption',{}).get('mana',[])):
        return fail('restricted_production')
    available=[initial[c]+sum(x[c] for x in production) for c in range(6)]
    if any(p>a for p,a in zip(paid,available,strict=True)):return fail('production_payment_mismatch')
    updated=next((p for p in state.get('players',[]) if p.get('systemSeatNumber')==row['seat']),None)
    if updated is not None and vector(updated.get('manaPool',[]))!=[a-p for a,p in zip(available,paid,strict=True)]:return fail('remaining_pool_mismatch')
    if updated is None and [a-p for a,p in zip(available,paid,strict=True)]!=initial:return fail('remaining_pool_unverified')
    if sum(paid)!=sum(cost['colored'])+cost['generic'] or any(a<b for a,b in zip(paid,cost['colored'])):
        return fail('unverified_payment_amount')
    if pool_spend:result['floating_payment']=pool_spend
    return dict(result,complete=True,reason='verified_mana_transition',production=production,payment=paid,
                following_state_id=state['gameStateId'],following_state_ids=state['_state_ids'])


def annotate_document(doc,path):
    """Attach proofs/labels only; neither future states nor offers become inputs."""
    original=json.load(gzip.open(path,'rt'));states=[]
    for block,direction,payload,_ in blocks(original['log']):
        if direction=='GreToClientEvent' and payload:
            for message in payload.get('greToClientEvent',{}).get('greToClientMessages',[]):
                if 'gameStateMessage' in message:states.append((block,message['gameStateMessage']))
    from .staged_attempt_inputs import annotate as annotate_attempt_inputs
    annotate_attempt_inputs(doc,states)
    seen=set();casting=None;event=0;resolving=None
    for index,row in enumerate(doc['responses']):
        row.pop('_staged_input',None);row.pop('_staged_payment',None);row.pop('_staged_declaration',None)
        # All information in _staged_input is from the current prompt, current
        # observation or a strictly earlier action/event, never this response.
        while event<len(states) and states[event][0]<row['block_index']:
            for a in states[event][1].get('annotations',[]):
                if 'AnnotationType_ResolutionStart' in a.get('type',[]) and len(a.get('affectedIds',[]))==1:resolving=a['affectedIds'][0]
                if 'AnnotationType_ResolutionComplete' in a.get('type',[]) and a.get('affectedIds')==[resolving]:resolving=None
                if (casting and 'AnnotationType_UserActionTaken' in a.get('type',[])
                        and a.get('affectorId')==casting['seat'] and details(a).get('actionType') in ([1],[2])):
                    casting=None
            event+=1
        if casting and (row.get('match_id'),row.get('game_number'))!=casting['game']:casting=None
        obs=doc['observations'][row['observation']]
        prompt={} if row['prompt'] is None else doc['prompts'][row['prompt']]
        req=prompt.get('payCostsReq')
        cost,source=cost_request(req or {})
        key=(row.get('match_id'),row.get('game_number'),source)
        if casting and req and casting['compatible'] and not req.get('effectCostReq'):
            objects={o['instanceId']:o for o in obs.get('gameObjects',[])}
            zones={z['zoneId']:z['type'] for z in obs.get('zones',[])}
            obj=objects.get(source,{})
            identity=(obj.get('type')=='GameObjectType_Card' and casting['ability'] is None and obj.get('grpId')==casting['group']) or (obj.get('type')=='GameObjectType_Ability' and casting['ability'] is not None and obj.get('grpId')==casting['ability'] and obj.get('parentId')==casting['origin'])
            if (identity and zones.get(obj.get('zoneId'))=='ZoneType_Stack'
                    and obj.get('controllerSeatId')==casting['seat']==row['seat']
                    and source not in casting['previous_stack']):
                if casting['cost'] is None:casting['cost']=cost
                row['_staged_input']=dict(source=source,cost=casting['cost'])
                if casting.get('declaration_response') is not None:
                    row['_staged_input']['declaration_response']=casting['declaration_response']
        if req and casting is None and not row.get('_staged_input') and resolving is not None and cost is not None:
            row['_staged_input']=dict(source=source,cost=cost,mode='resolution',resolving=resolving)
        if req and row['response_type']=='ClientMessageType_PerformAutoTapActionsResp':
            stop=doc['responses'][index+1]['block_index'] if index+1<len(doc['responses']) else float('inf')
            following=[s for b,s in states if row['block_index']<b<stop]
            row['_staged_payment']=response_plan(row,obs,prompt,following,key in seen)
        if req and source is not None:seen.add(key)
        typ=row['response_type'].removeprefix('ClientMessageType_')
        if typ=='PerformActionResp':
            selected=(row.get('response') or {}).get('performActionResp',{}).get('actions',[])
            casts=[a for a in selected if a.get('actionType','').startswith('ActionType_Cast') or a.get('actionType')=='ActionType_Activate']
            if len(casts)==1 and len(selected)==1:
                stop=next((other['block_index'] for other in doc['responses'][index+1:]
                    if (other.get('match_id'),other.get('game_number'))!=(row.get('match_id'),row.get('game_number'))
                    or other['response_type']=='ClientMessageType_PerformActionResp'
                    and any(a.get('actionType')!='ActionType_Activate_Mana' for a in other['response'].get('performActionResp',{}).get('actions',[]))),float('inf'))
                declaration=staged_declarations.declaration(row,obs,prompt,[s for b,s in states if row['block_index']<b<stop])
                if declaration:row['_staged_declaration']=declaration
                obj=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==casts[0].get('instanceId')),{})
                zones={z['zoneId']:z['type'] for z in obs.get('zones',[])}
                casting=dict(seat=row['seat'],group=obj.get('grpId',casts[0].get('grpId')),origin=casts[0].get('instanceId'),
                    ability=casts[0].get('abilityGrpId') if casts[0].get('actionType')=='ActionType_Activate' else None,cost=None,compatible=True,
                    game=(row.get('match_id'),row.get('game_number')),
                    previous_stack={o['instanceId'] for o in obs.get('gameObjects',[])
                                    if zones.get(o.get('zoneId'))=='ZoneType_Stack'})
                if declaration and declaration['selected'] is not None:
                    casting['cost']=declaration['costs'][declaration['selected']]
                    casting['declaration_response']=row['index']
            elif req and casting:
                casting['compatible'] &= all(a.get('actionType')=='ActionType_Activate_Mana' for a in selected)
            elif 'actionsAvailableReq' in prompt:casting=None
        elif typ in ('PerformAutoTapActionsResp','CancelActionReq','UndoReq'):
            casting=None
        elif req and casting:casting['compatible']=False
        if row.get('server_rejected') or row.get('server_rewound'):casting=None
    # An automatic solution can suspend for an explicit material selection.
    # Link those responses into one ordered transaction, but preserve each
    # original response's unit training weight and provenance separately.
    for index,row in enumerate(doc['responses']):
        row.pop('_staged_transaction',None)
        row.pop('_staged_anchor',None)
    for index,row in enumerate(doc['responses']):
        plan=row.get('_staged_payment')
        if not plan or plan.get('complete') or not row.get('_staged_input'):continue
        continuations=[]
        for other in doc['responses'][index+1:]:
            if (other['seat'],other.get('match_id'),other.get('game_number'))!=(row['seat'],row.get('match_id'),row.get('game_number')):break
            if other['response_type']!='ClientMessageType_EffectCostResp' or other.get('server_rejected') or other.get('server_rewound'):break
            continuations.append(other)
        if not continuations:continue
        last=index+len(continuations)
        stop=doc['responses'][last+1]['block_index'] if last+1<len(doc['responses']) else float('inf')
        obs=doc['observations'][row['observation']];prompt=doc['prompts'][row['prompt']]
        joined=response_plan(row,obs,prompt,[s for b,s in states if row['block_index']<b<stop])
        if not joined['complete']:continue
        selections=[]
        for other in continuations:
            req=doc['prompts'][other['prompt']].get('payCostsReq',{}).get('effectCostReq',{})
            body=other['response'].get('effectCostResp',{})
            ids=body.get('costSelection',{}).get('ids',[])
            if body.get('effectCostType')!='EffectCostType_Select' or len(ids)!=1:break
            matches=[r for r in joined['effects'] if r.get('material')==ids[0]]
            if len(matches)!=1:break
            matches[0]['material_owner']=other['index']
            matches[0]['material_request']=req.get('costSelection',{})
            selections.append(other)
        if len(selections)!=len(continuations):continue
        transaction=dict(owner=row['index'],response=row['response'],input=row['_staged_input'],plan=joined)
        row['_staged_payment']=joined;row['_staged_transaction']=transaction
        for other in continuations:
            other['_staged_transaction']=transaction
            other['_staged_anchor']=dict(observation=obs,prompt=prompt)
    from .staged_embedded import annotate
    annotate(doc,states)
    from .staged_chain import annotate as annotate_chain
    annotate_chain(doc,states)
    return doc


def expand_autotap(projector,response):
    from .arena_hartford_native import SourceGap
    transaction=projector.row.get('_staged_transaction')
    plan=transaction['plan'] if transaction else projector.row.get('_staged_payment')
    if transaction:response=transaction['response']
    owner=transaction['owner'] if transaction else projector.row['index']
    projector.staged_owner=owner
    if not plan or plan.get('version')!=VERSION:raise SourceGap('staged_payment_trace_required')
    if plan.get('first') is None and not plan['complete']:raise SourceGap('staged_payment:'+plan['reason'])
    req=projector.prompt['payCostsReq'];solutions=req['autoTapActionsReq']['autoTapSolutions']
    body=response.get('performAutoTapActionsResp',{});chosen=body.get('autoTapSolutionIndex',body.get('solutionIndex',0))
    selected,_=staged_floating.split(solutions[chosen]['autoTapActions']);offers=[]
    for offer in req.get('paymentActions',{}).get('actions',[]):
        for option in offer.get('manaPaymentOptions',[]):
            try:production=vector(option.get('mana',[]))
            except ValueError:continue
            a=projector.offer_action(offer,req['paymentActions']['actions'])
            a['production']=production
            offers.append((offer,a))
        # PR 687 also admits deferring a costly color choice until the child
        # cost is paid. This option follows from the ability, never the label.
        if (mana_readiness(offer.get('abilityGrpId')) or {}).get('late_choice'):
            a=projector.offer_action(offer,req['paymentActions']['actions'])
            a['production']=[0]*6
            offers.append((offer,a))
    if not offers and not (plan['complete'] and not plan['execution_order']):raise SourceGap('staged_mana_offers_missing')
    raw=projector.raw;causal=transaction['input'] if transaction else projector.row.get('_staged_input');source=None
    resolution=bool(causal and causal.get('mode')=='resolution')
    decision='resolution_mana' if resolution else 'pay_costs'
    pay_kind='PayResolutionMana' if resolution else 'PayCosts'
    control='DeclineResolutionMana' if resolution else 'EndManaWindow'
    def root_domain(pool,cost):
        options,factored=payment_menu(pool,cost)
        for action in options:action['kind']=pay_kind
        raw['mana_payment']=dict(required=cost['colored'],generic=cost['generic'],available=pool) if options and not resolution else None
        return options,factored
    if causal:
        cost,source=causal['cost'],causal['source']
    if resolution:
        # The victim is already on the stack. Only the currently resolving
        # trigger leaves that stack, and no casting attempt is reopened.
        resolver=causal['resolving']
        raw['resolving']=next((p for p in raw['stack'] if p.get('id')==resolver),None)
        raw['stack']=[p for p in raw['stack'] if p.get('id')!=resolver]
        if projector.by_native.get(resolver,{}).get('type')=='GameObjectType_Ability':
            raw['objects']=[o for o in raw['objects'] if o['id']!=resolver]
        raw['announcing']=None;raw['_staged_context']={'staged.known':True}
        # TargetSpec and TriggeringObject are prior server facts. A ward
        # trigger references the already committed victim, not a new cast.
        related=any(a.get('affectorId')==resolver and source in a.get('affectedIds',[])
                    and set(a.get('type',[])) & {'AnnotationType_TargetSpec','AnnotationType_TriggeringObject'}
                    for a in projector.observation.get('persistentAnnotations',[]))
        victim=source if related and any(p.get('id')==source for p in raw['stack']) else None
        raw['resolution_payment']=dict(payer=raw['actor'],cost=cost,alternatives=[],life=None,exile=False,victim=victim)
    elif causal:
        raw['_staged_context']={'staged.known':True,'staged.present':True,'staged.own':True,
            'staged.stage.generate_mana':True,'staged.can_end_mana_window':True}
        if cost is not None:
            raw['_staged_context'].update(zip(contract.CONTEXT_NUMBERS,[*cost['colored'],cost['generic']],strict=True))
        target=projector.by_native.get(source,{})
        projector.source(target.get('parentId',source) if target.get('type')=='GameObjectType_Ability' else source)
        if target.get('type')=='GameObjectType_Ability':raw['objects']=[o for o in raw['objects'] if o['id']!=source]
        pending=next((p for p in raw['stack'] if p.get('id')==source),None)
        if pending:
            raw['announcing'].update(targets=pending['targets'])
            raw['stack']=[p for p in raw['stack'] if p.get('id')!=source]
            raw['_native_context']['stack_targets_unknown']=(not pending.get('targets_known',False)
                or any(not p.get('targets_known',False) for p in raw['stack']))
        if 'prior_target' in causal:
            raw['announcing']['targets']=[dict(group=0,target=projector.engine_target(causal['prior_target']))]
    packets=staged_floating.packets(projector.observation,projector.row['seat'])
    protected={source, (raw.get('resolving') or {}).get('id')}
    raw['objects']=[o for o in raw['objects'] if o['id'] not in packets or o['id'] in protected]
    consumed=set();indices=plan['execution_order'] if plan['complete'] else [plan['first']]
    def available_offers():
        life=raw['players'][projector.row['seat']-1]['life']
        return [(o,a) for o,a in offers if not (o.get('instanceId') in consumed and (mana_readiness(o.get('abilityGrpId')) or {}).get('tap',True))
                and (not (mana_readiness(o.get('abilityGrpId')) or {}).get('life') or life is None or life>=mana_readiness(o.get('abilityGrpId'))['life'])]
    for index in indices:
        item=selected[index]
        try:wanted=vector(item.get('manaPaymentOption',{}).get('mana',[]))
        except ValueError as error:raise SourceGap(str(error)) from error
        available=available_offers()
        positives=[i for i,(o,a) in enumerate(available) if o.get('instanceId')==item.get('instanceId')
                   and o.get('abilityGrpId')==item.get('abilityGrpId') and a['production']==wanted]
        if not positives:raise SourceGap('staged_selected_mana_not_offered')
        controls=[{'kind':control}] if causal else []
        target={} if resolution else projector.by_native.get(source,{})
        pool=mana_provenance.available(raw,target,target.get('type')=='GameObjectType_Ability')
        pay_options,_=root_domain(pool,causal['cost'] if causal else None)
        projector.emit(decision,[a for _,a in available]+controls+pay_options,positives)
        if not plan['complete']:break
        if not intrinsic_shortcut(projector,item):
            # Printed AnnounceMana opens an owned child even when its mana cost
            # is zero. The effect commits only on the child's concrete payment.
            parent=deepcopy(raw.get('announcing'));parent_context=deepcopy(raw['_staged_context'])
            projector.source(item['instanceId'])
            raw['_staged_context']=dict(parent_context,**{'staged.nested':not resolution,'staged.present':True,'staged.own':True,
                'staged.stage.generate_mana':True,'staged.can_end_mana_window':True})
            raw['_staged_context'].update({k:0 for k in contract.CONTEXT_NUMBERS})
            effect=plan['effects'][index]
            if effect.get('additional_tap'):
                raw['mana_payment']=None
                material=effect['material'];request=effect.get('material_request')
                if request:
                    pool=request.get('ids',[])
                else:
                    # Without a server selection offer, a complete battlefield
                    # is required to reconstruct the material domain.
                    if not projector.observation.get('stateComplete'):raise SourceGap('material_domain_unobserved')
                    pool=[o['id'] for o in raw['objects'] if o['zone']=='Battlefield'
                          and o['controller']==raw['actor'] and not o['tapped'] and o['id']!=item['instanceId']]
                actions=[dict(kind='ChooseAdditionalCost',object=dict(card=i)) for i in pool]+[{'kind':'EndManaWindow'}]
                projector.staged_owner=effect.get('material_owner',owner)
                projector.emit('additional_cost',actions,[i for i,a in enumerate(actions) if a.get('object',{}).get('card')==material])
                projector.staged_owner=owner
                raw['_staged_context']['staged.can_reset_selection']=True
            # The pinned engine has no mana-generation choices while paying a
            # zero-mana child. Retaining the parent's offers invents actions.
            child=[{'kind':'EndManaWindow'},{'kind':'PayCosts','payment':[0]*6}]
            if effect.get('additional_tap'):child.insert(1,{'kind':'ResetCostSelection'})
            child_pool=mana_provenance.available(raw,projector.by_native.get(item['instanceId'],{}),True)
            raw['mana_payment']=dict(required=[0]*6,generic=0,available=child_pool)
            projector.emit('pay_costs',child,[len(child)-1])
            raw['announcing']=parent
            raw['_staged_context']=dict(parent_context,**{'staged.last_present':True,
                'staged.last_own':True,'staged.last_same_turn':True,'staged.last.completed':True})
        consumed.add(item['instanceId'])
        if plan['effects'][index].get('material') is not None:consumed.add(plan['effects'][index]['material'])
        for obj in raw['objects']:
            if obj['id']==item['instanceId'] or obj['id']==plan['effects'][index].get('material'):obj['tapped']=True
            if obj['id']==item['instanceId'] and plan['effects'][index].get('sacrifice'):
                obj.update(zone='Graveyard',tapped=False,counters={},damage=None)
        player=raw['players'][projector.row['seat']-1]
        mana_provenance.produced(raw,wanted,plan['effects'][index].get('treasure',False),plan['effects'][index].get('restriction','Unrestricted'))
        player['mana']=[a+b for a,b in zip(player['mana'],wanted,strict=True)]
        if plan['effects'][index]['life']:player['life']-=plan['effects'][index]['life']
    if plan['complete']:
        remaining=[a for _,a in available_offers()]
        # Concrete PayCosts is admitted during an open mana window and finishes
        # a funded spell directly; explicit EndManaWindow is not mandatory.
        target={} if resolution else projector.by_native.get(source,{})
        pool=mana_provenance.available(raw,target,target.get('type')=='GameObjectType_Ability');cost=causal['cost']
        pay_options,factored=root_domain(pool,cost)
        actions=remaining+[{'kind':control}]+pay_options
        positive={'kind':pay_kind,'payment':[None]*6 if factored else plan['payment']}
        projector.emit(decision,actions,[i for i,a in enumerate(actions) if a==positive])
        if factored:
            def choose(actions,context,extras):
                color=context['group_index'];value=plan['payment'][color]
                if context.get('number_digit'):
                    value=((value-context['minimum'])//10**(context['remaining_digits']-1))%10
                positives=[i for i,a in enumerate(actions) if a['payment'][color]==value]
                projector.emit(decision,actions,positives,context=context,extras=extras)
                return positives[0]
            actual=payment_domains.factors(dict(required=cost['colored'],generic=cost['generic'],available=pool),pay_kind,choose)
            if actual!=plan['payment']:raise SourceGap('payment_factor_mismatch')
        projector.staged_detail='staged_complete'
    else:projector.staged_detail='staged_partial:'+plan['reason']
