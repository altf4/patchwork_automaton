"""Link an announcement to the later responses that finish the same attempt."""
from bisect import bisect_right, bisect_left
from copy import deepcopy


def normal_route(row, obs, prompt):
    from .staged_embedded import metadata
    from .staged_replay import cost_request

    actions = row.get('response', {}).get('performActionResp', {}).get('actions', [])
    if len(actions) != 1 or actions[0].get('actionType') != 'ActionType_Cast':
        return None
    action = actions[0]
    origin = action.get('instanceId')
    obj = next((o for o in obs.get('gameObjects', []) if o['instanceId'] == origin), {})
    template = metadata()['groups'].get(str(obj.get('grpId')), {})
    phase = template.get('initial_decision')
    if (phase not in ('pay_costs', 'targets', 'kicker', 'offspring', 'spell_cost')
            or template.get('engine_error') or template.get('additional_cost') != 'None'
            or template.get('x_symbols') != 0 or template.get('alternative_guard') != 'None'):
        return None
    hand = next((z for z in obs.get('zones', []) if z['zoneId'] == obj.get('zoneId')
                 and z['type'] == 'ZoneType_Hand'), None)
    stack = next((z for z in obs.get('zones', []) if z['type'] == 'ZoneType_Stack'), None)
    if (hand is None or stack is None or obj.get('controllerSeatId') != row['seat']
            or obj.get('type') != 'GameObjectType_Card'):
        return None
    offers = prompt.get('actionsAvailableReq', {}).get('actions', [])
    matches = [o for o in offers if o['actionType'] == 'ActionType_Cast' and o.get('instanceId') == origin
               and o.get('alternativeGrpId') == action.get('alternativeGrpId')]
    if len(matches) != 1:
        return None
    declaration = row.get('_staged_declaration', {})
    if phase == 'spell_cost':
        if declaration.get('selected') is None:
            return None
        cost = declaration['costs'][declaration['selected']]
    else:
        if action.get('alternativeGrpId') or template.get('evoke_costs') or len(template['normal_costs']) != 1:
            return None
        cost, _ = cost_request(dict(manaCost=[dict(c, objectId=origin) for c in matches[0].get('manaCost', [])]))
        if not matches[0].get('manaCost') and template['normal_costs'] == [dict(colored=[0]*6, generic=0)]:
            cost = template['normal_costs'][0]
    if cost is None:
        return None
    return dict(origin=origin, group=obj['grpId'], hand=hand['zoneId'], stack=stack['zoneId'],
                phase=phase, cost=cost, solution=action.get('autoTapSolution', {'autoTapActions': []}),
                offers=[o for o in offers if o['actionType'] == 'ActionType_Activate_Mana'])


def single_target(req):
    groups = req.get('targets', [])
    if len(groups) == 1 and groups[0].get('minTargets') == groups[0].get('maxTargets') == 1:
        return groups[0]
    return None


def binary_declaration(row, prompt, source, phase):
    from .arena_state import metadata
    from .action_semantics import normalize_ability_text
    from .staged_replay import cost_request

    req = prompt.get('castingTimeOptionsReq', {}).get('castingTimeOptionReq', [])
    if len(req) != 2:
        return None
    done = [o for o in req if o['castingTimeOptionType'] == 'CastingTimeOptionType_Done']
    kind = 'Kicker' if phase == 'kicker' else 'AdditionalCost'
    yes = [o for o in req if o['castingTimeOptionType'] == 'CastingTimeOptionType_' + kind
           and o.get('affectedId') == o.get('affectorId') == source
           and normalize_ability_text(metadata()['abilities'].get(str(o.get('grpId')), '')).startswith(phase + ' ')]
    if len(done) != 1 or len(yes) != 1:
        return None
    body = row['response'].get('castingTimeOptionsResp', {}).get('castingTimeOptionResp', {})
    match = [o for o in req if o['castingTimeOptionType'] == body.get('castingTimeOptionType')
             and o.get('ctoId') == body.get('ctoId')]
    if len(match) != 1:
        return None
    chosen = match[0]
    cost, recipient = cost_request(chosen)
    if cost is None or recipient != source:
        return None
    return dict(phase=phase, source=source, pay=chosen is yes[0], cost=cost), chosen.get('autoTapSolution')


def embedded_suffix(row, observation, initial, route, source, cost, solution, following, target=None):
    from .staged_replay import COLORS, details, payment_following, response_plan, static_mana_options

    # Prior detailed offers are reusable while every source and both players
    # are unchanged, and only for options listed in the latest summary.
    def board(obs):
        battlefield = {z['zoneId'] for z in obs.get('zones', []) if z['type'] == 'ZoneType_Battlefield'}
        return {o['instanceId']: o for o in obs.get('gameObjects', []) if o.get('zoneId') in battlefield}
    def key(a):
        return (a.get('instanceId'), a.get('abilityGrpId'))
    current = [a['action'] for a in observation.get('actions', [])
               if a.get('seatId') == row['seat'] and a['action']['actionType'] == 'ActionType_Activate_Mana']
    prior = {key(a):a for a in route['offers']}
    current_by_key = {key(a):a for a in current}
    if (observation.get('turnInfo') != initial.get('turnInfo')
            or observation.get('players') != initial.get('players') or board(observation) != board(initial)
            or len(prior) != len(route['offers']) or len(current_by_key) != len(current)):
        return None
    offers = [a for a in route['offers'] if key(a) in current_by_key]
    for item in current:
        if key(item) in prior:
            continue
        options = static_mana_options(item.get('abilityGrpId'))
        if options is None:
            return None
        offers.append(dict(item,manaPaymentOptions=options))
    state, error = payment_following(row, source, following)
    if error:
        return None
    if target is not None:
        # This server click submits the exact target already chosen in the
        # previous response. The engine has already advanced past that click.
        markers = [a for a in state['annotations'] if a.get('type') == ['AnnotationType_PlayerSubmittedTargets']
                   and a.get('affectorId') == row['seat'] and a.get('affectedIds') == [source]]
        if len(markers) != 1:
            return None
        state['annotations'] = [a for a in state['annotations'] if a not in markers]
        records = [a for a in state['persistentAnnotations'] if a.get('type') == ['AnnotationType_TargetSpec']
                   and a.get('affectorId') == source and a.get('affectedIds') == [target]
                   and len(details(a).get('index', [])) == 1]
        if len(records) != 1:
            return None
        state['persistentAnnotations'] = [a for a in state['persistentAnnotations'] if a not in records]
    rows = [dict(objectId=source, color=['ManaColor_'+c], count=v)
            for c,v in zip((*COLORS, 'Generic'), [*cost['colored'], cost['generic']], strict=True) if v]
    if not rows:
        rows = [dict(objectId=source, color=['ManaColor_Generic'], count=0)]
    prompt = dict(payCostsReq=dict(manaCost=rows, paymentActions=dict(actions=offers if sum(cost['colored'])+cost['generic'] else []),
                  autoTapActionsReq=dict(autoTapSolutions=[solution])))
    virtual = {k: deepcopy(v) for k,v in row.items() if not k.startswith('_staged_')}
    virtual.update(response_type='ClientMessageType_PerformAutoTapActionsResp', response=dict(performAutoTapActionsResp={}),
                   _staged_input=dict(source=source, cost=cost))
    if target is not None:
        virtual['_staged_input']['prior_target'] = target
    plan = response_plan(virtual, observation, prompt, [state])
    if not plan['complete']:
        return None
    plan['following_state_ids'] = state['_state_ids']
    return dict(input=virtual['_staged_input'], prompt=prompt, plan=plan)


def annotate(doc, states):
    from .staged_replay import details

    rows = doc['responses']
    blocks = [b for b,_ in states]
    for row in rows:
        row.pop('_staged_cast_step', None)
        row.pop('_staged_cast_suffix', None)

    for index, root in enumerate(rows):
        record = root.get('_staged_announcement')
        if (not record or record['complete'] or root.get('server_rejected') or root.get('server_rewound')
                or root.get('prompt') is None or not root.get('quality', {}).get('state_id_matches')):
            continue
        initial = doc['observations'][root['observation']]
        route = normal_route(root, initial, doc['prompts'][root['prompt']])
        if route is None:
            continue
        phase = route['phase']
        origin = route['origin']
        source = target = None
        transferred = submitted = False
        previous = root['game_state_id']
        position = bisect_right(blocks, root['block_index'])
        cost = route['cost']
        solution = route['solution']
        for current in range(index+1, len(rows)):
            row = rows[current]
            if (any(root.get(k) != row.get(k) for k in ('seat','match_id','game_number'))
                    or row.get('server_rejected') or row.get('server_rewound') or not row.get('quality', {}).get('state_id_matches')
                    or row.get('prompt') is None):
                break
            crossed = False
            while position < len(states) and states[position][0] < row['block_index']:
                state = states[position][1]; position += 1
                if state.get('prevGameStateId') != previous:
                    crossed = True
                    break
                previous = state['gameStateId']
                for event in state.get('annotations', []):
                    kinds = event.get('type', [])
                    d = details(event)
                    if kinds == ['AnnotationType_ObjectIdChanged'] and d.get('orig_id') == [origin]:
                        ids = d.get('new_id', [])
                        if source is not None or len(ids) != 1:
                            crossed = True
                            break
                        source = ids[0]
                    if kinds == ['AnnotationType_ZoneTransfer'] and event.get('affectedIds') == [source]:
                        category = next((v.get('valueString') for v in event.get('details', []) if v['key'] == 'category'), None)
                        if transferred or d.get('zone_src') != [route['hand']] or d.get('zone_dest') != [route['stack']] or category != ['CastSpell']:
                            crossed = True
                            break
                        transferred = True
                    if ('AnnotationType_UserActionTaken' in kinds and d.get('actionType') in ([1], [2])
                            and event.get('affectorId') == row['seat']):
                        crossed = True
                        break
                if crossed:
                    break
            if crossed or not transferred or previous != row['game_state_id']:
                break
            obs = doc['observations'][row['observation']]
            if not any(o['instanceId'] == source and o.get('grpId') == route['group']
                       and o.get('zoneId') == route['stack'] and o.get('controllerSeatId') == row['seat']
                       for o in obs.get('gameObjects', [])):
                break
            prompt = doc['prompts'][row['prompt']]
            kind = row['response_type'].removeprefix('ClientMessageType_')
            if kind == 'PerformAutoTapActionsResp':
                payment = row.get('_staged_payment', {})
                causal = row.get('_staged_input', {})
                if (payment.get('complete') and causal.get('source') == source and causal.get('cost') == cost
                        and causal.get('mode') != 'resolution' and phase not in ('kicker', 'offspring', 'targets')):
                    record.update(complete=True, reason='verified_recorded_cast_continuation', payment_response=row['index'])
                break
            if kind == 'CastingTimeOptionsResp' and phase in ('kicker', 'offspring'):
                choice = binary_declaration(row, prompt, source, phase)
                if choice is None:
                    break
                step, alternate_solution = choice
                row['_staged_cast_step'] = step
                cost = step['cost']
                if alternate_solution is not None:
                    solution = alternate_solution
                phase = 'after_option'
            elif kind in ('SelectTargetsResp', 'SubmitTargetsReq') and phase in ('targets', 'after_option', 'spell_cost') and not submitted:
                req = prompt.get('selectTargetsReq', {})
                group = single_target(req)
                if group is None or req.get('sourceId') != source:
                    break
                offered = group.get('targets', [])
                if kind == 'SelectTargetsResp' and target is None:
                    body = row['response'].get('selectTargetsResp', {}).get('target', {})
                    choices = body.get('targets', [])
                    if (len(choices) != 1 or body.get('targetIdx',0) != group.get('targetIdx',0)
                            or choices[0].get('legalAction','SelectAction_Select') != 'SelectAction_Select'
                            or not all(o.get('legalAction','SelectAction_Select') == 'SelectAction_Select' for o in offered)
                            or not any(o.get('targetInstanceId') == choices[0].get('targetInstanceId') for o in offered)):
                        break
                    target = choices[0]['targetInstanceId']
                    row['_staged_cast_step'] = dict(phase='targets', source=source)
                    continue
                if (kind != 'SubmitTargetsReq' or target is None or group.get('selectedTargets') != 1
                        or [o['targetInstanceId'] for o in offered if o.get('legalAction') == 'SelectAction_Unselect'] != [target]):
                    break
                row['_staged_cast_step'] = dict(phase='target_confirmation', source=source)
                submitted = True
                phase = 'pay_costs'
            else:
                break
            stop = rows[current+1]['block_index'] if current+1 < len(rows) else float('inf')
            following = [s for _,s in states[bisect_right(blocks,row['block_index']):bisect_left(blocks,stop)]]
            suffix = embedded_suffix(row, obs, initial, route, source, cost, solution, following,
                                     target if submitted else None)
            if suffix is not None:
                row['_staged_cast_suffix'] = suffix
                record.update(complete=True, reason='verified_embedded_cast_continuation', payment_response=row['index'])
                break
