"""Causal correction of Arena's early tapping of an activation's own source.

RustMage defers that tap cost until final payment. The witness must be strictly
earlier than the reconstructed decision; a future commit cannot certify input.
"""
from copy import deepcopy


def tap_cost(group):
    from .arena_state import metadata
    from .action_semantics import normalize_ability_text
    text=normalize_ability_text(metadata()['abilities'].get(str(group),''))
    return ':' in text and '{t}' in text.split(':',1)[0]


def annotate(doc,states):
    from .staged_replay import details
    pending=None;event=0
    for row in doc['responses']:
        row.pop('_staged_deferred_tap',None)
        while event<len(states) and states[event][0]<row['block_index']:
            state=states[event][1];event+=1
            if pending is None:continue
            if state.get('prevGameStateId')!=pending['state']:
                pending=None;continue
            pending['state']=state['gameStateId']
            for a in state.get('annotations',[]):
                if a.get('type')==['AnnotationType_AbilityInstanceCreated'] and a.get('affectorId')==pending['source']:
                    children=[o for o in state.get('gameObjects',[]) if o.get('instanceId') in a.get('affectedIds',[])
                              and o.get('grpId')==pending['ability'] and o.get('parentId')==pending['source']]
                    if len(children)==1 and pending.get('packet') is None:pending['packet']=children[0]['instanceId']
                if a.get('type')==['AnnotationType_TappedUntappedPermanent'] and a.get('affectedIds')==[pending['source']]:
                    if a.get('affectorId')==pending.get('packet') and details(a).get('tapped')==[1] and pending.get('tap_event') is None:
                        pending['tap_event']=a['id'];pending['tap_state']=state['gameStateId']
                    else:pending=None;break
                if a.get('type')==['AnnotationType_UserActionTaken'] and a.get('affectedIds')==[pending.get('packet')] and details(a).get('actionType')==[2]:
                    pending=None;break
        game=(row.get('match_id'),row.get('game_number'))
        if pending and pending['game']!=game:pending=None
        obs=doc['observations'][row['observation']]
        if pending and pending.get('tap_event') is not None and row.get('quality',{}).get('state_id_matches'):
            source=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==pending['source']),{})
            packet=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==pending.get('packet')), {})
            if (source.get('isTapped') and source.get('controllerSeatId')==row['seat']==pending['seat']
                    and packet.get('parentId')==pending['source'] and packet.get('grpId')==pending['ability']
                    and any(z['zoneId']==source.get('zoneId') and z['type']=='ZoneType_Battlefield' for z in obs.get('zones',[]))
                    and type(row.get('game_state_id')) is int and pending['tap_state']<=row['game_state_id']):
                row['_staged_deferred_tap']={k:pending[k] for k in ('source','packet','ability','announcement','tap_event','tap_state')}
        kind=row['response_type'].removeprefix('ClientMessageType_')
        if kind=='PerformActionResp':
            selected=(row.get('response') or {}).get('performActionResp',{}).get('actions',[])
            if len(selected)==1 and selected[0].get('actionType')=='ActionType_Activate' and tap_cost(selected[0].get('abilityGrpId')):
                action=selected[0];source=next((o for o in obs.get('gameObjects',[]) if o['instanceId']==action.get('instanceId')), {})
                pending=None
                if source and not source.get('isTapped'):
                    pending=dict(source=source['instanceId'],ability=action['abilityGrpId'],announcement=row['index'],
                        seat=row['seat'],state=row['game_state_id'],game=game)
            elif any(a.get('actionType')!='ActionType_Activate_Mana' for a in selected):pending=None
        if kind in ('CancelActionReq','UndoReq') or row.get('server_rejected') or row.get('server_rewound'):pending=None


def observation(row,obs):
    deferred=row.get('_staged_deferred_tap')
    if not deferred:return obs
    result=deepcopy(obs)
    for o in result.get('gameObjects',[]):
        if o['instanceId']==deferred['source']:o['isTapped']=False
    return result
