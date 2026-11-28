"""Grade a native scry across every possible unseen next card, by multiplicity."""
from collections import defaultdict
from copy import deepcopy
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, replay_setup
from .tactical_spells import _choose, board

FAMILIES = ('card_selection', 'playing_to_outs')
BLOCKERS = {'Forest':('Grizzly Bears','Thornweald Archer','Dragon Sniper'),
            'Plains':('Savannah Lions',"Healer's Hawk","Bishop's Soldier"),
            'Island':('Landscape Painter','Piranha Fly'),
            'Mountain':('Goblin Piker','Swab Goblin')}
ATTACKERS = {'Island':'Piranha Fly','Forest':'Ordinary Bear','Mountain':'Hill Giant','Plains':'Leonin Skyhunter'}


def generate_selection(runtime, seed, family):
    rng = random.Random(seed)
    i = rng.randrange(2)
    actor = f'P{i}'
    foe = f'P{1-i}'
    color = rng.choice(tuple(BLOCKERS))
    enemy_land = rng.choice(tuple(ATTACKERS))
    palette = list(dict.fromkeys(('Island', color)))
    hands = [[],[]]
    lands = [[],[]]
    lands[i], lands[1-i] = palette, enemy_land
    hands[i] = ['Opt'] + ([rng.choice(BLOCKERS[color])] if rng.randrange(2) else [])
    if family == 'playing_to_outs':
        hands[1-i] = [ATTACKERS[enemy_land]]
    starting = rng.choice((actor,foe))
    decks = opening_decks(runtime,seed,starting,hands,lands,size=48)
    setup = Setup(seed,starting,decks,[],dict(family=family, roles=hands))
    # Place creatures in the unknown library. The opening hand stays fixed. All
    # later probability calculations condition on the cards actually observed.
    with open_game(runtime,setup) as (game,_):
        offset = i * len(decks[0])
        fixed = {o['id']-offset for o in game.observe(actor)['objects'] if o['owner']==actor and o['zone']=='Hand'}
    for slot in sorted(rng.sample(sorted(set(range(48))-fixed), rng.randint(8,21))):
        decks[i][slot] = rng.choice((*BLOCKERS[color], *BLOCKERS['Island']))
    target_lands = rng.randint(1,3) if family == 'card_selection' else rng.randint(2,4)
    with open_game(runtime,setup) as (game,r):
        for _ in range(1050):
            if r['outcome']:
                break
            if r['actor']==actor and r['decision']=='library_choice':
                return setup
            acts = r['actions']
            objs = {o['id']:o for o in r['objects']}
            own = r['actor']==actor
            if r['decision']=='pay_costs':
                a = AUTO_PAY
            elif r['decision']=='priority' and r['step']=='Main1' and r['active']==r['actor']:
                played = [o['name'] for o in objs.values() if o['zone']=='Battlefield' and o['controller']==r['actor']
                          and o['name'] in BASIC_LANDS]
                a = None
                attackers = board(r,foe)
                lethal = len(attackers)==1 and attackers[0]['power'] >= r['players'][i]['life']
                if own and len(played)>=target_lands and (family=='card_selection' or lethal):
                    a = next((a for a in acts if a['kind']=='AnnounceCast' and objs[a['card']]['name']=='Opt'), None)
                if a is None and (not own or len(played)<target_lands):
                    candidates = [a for a in acts if a['kind']=='PlayLand']
                    a = min(candidates, key=lambda m: played.count(objs[m['card']]['name']), default=None)
                if a is None and not own:
                    a = _choose(acts,'AnnounceCast')
                a = a or _choose(acts,'Pass')
            elif r['decision']=='attackers' and r['actor']==foe and family=='playing_to_outs':
                a = next((a for a in acts if a['kind']=='Attack' and
                          objs[a['card']]['power']<r['players'][i]['life']),None) or _choose(acts,'FinishAttackers')
            else:
                discards = [a for a in acts if a['kind']=='Discard' and objs[a['card']]['name']!='Opt']
                # Discard redundant copies first. Keep the source of the puzzle.
                a = (discards[0] if discards else _choose(acts,'Keep','FinishOpeningHand','Pass','FinishAttackers','FinishBlockers'))
            if a is None:
                raise SetupRejected(f'Unsupported scry setup {r["decision"]}')
            setup.actions.append(a)
            r=apply_action(game,r,a)
    raise SetupRejected('Scry decision unreachable')


def _resolve_draw(game, view, choice, step):
    actor = view['actor']
    old = {o['id'] for o in view['objects'] if o['zone']=='Hand' and o['owner']==actor}
    r=step(game,view,choice)
    for _ in range(16):
        if r['decision']=='priority' and r['actor']==actor and not r['stack'] and not r.get('resolving'):
            new = [o for o in r['objects'] if o['zone']=='Hand' and o['owner']==actor and o['id'] not in old]
            if len(new)!=1:
                raise SetupRejected('Expected exactly one newly drawn card')
            return r, new[0]
        a=_choose(r['actions'],'Pass')
        if a is None:
            break
        r=step(game,r,a)
    raise SetupRejected('Opt did not resolve through ordinary priority')


def _develop(game, view, must_block, step):
    actor=view['actor']
    foe='P1' if actor=='P0' else 'P0'
    legal_lands = {}
    by_id={o['id']:o for o in view['objects']}
    for a in view['actions']:
        if a['kind']=='PlayLand':
            legal_lands.setdefault(by_id[a['card']]['name'],a)
    for land in (None,*legal_lands.values()):
        with game.clone() as position:
            r=step(position,view,land) if land else view
            for cast in (a for a in r['actions'] if a['kind']=='AnnounceCast'):
                with position.clone() as trial:
                    v=step(trial,r,cast)
                    deployed=False
                    for _ in range(100):
                        if v['outcome']:
                            break
                        bodies=board(v,actor)
                        if any(o['id']==cast['card'] for o in bodies):
                            deployed=True
                        if deployed and not must_block:
                            return True
                        if v['decision']=='blockers' and v['active']==foe:
                            if deployed and any(a['kind']=='Block' for a in v['actions']):
                                return True
                            break
                        if v['decision']=='pay_costs':
                            move=AUTO_PAY
                        elif v['decision']=='attackers' and v['actor']==foe:
                            move=_choose(v['actions'],'Attack','FinishAttackers')
                        else:
                            move=_choose(v['actions'],'Pass','FinishAttackers','FinishBlockers','Discard')
                        if move is None:
                            raise SetupRejected(f'Unsupported development continuation {v["decision"]}')
                        v=step(trial,v,move)
    return False


def solve_selection(game,raw,family,*,runtime,setup,max_nodes=6000,select_action=None):
    nodes = 0
    def step(branch, view, move):
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise SetupRejected('Conditional draw search budget exhausted')
        return apply_action(branch, view, move)

    actor=raw['actor']
    i=int(actor[1])
    choices=[a for a in raw['actions'] if a['kind']!='Concede']
    if (len(choices)!=2 or {a.get('destination') for a in choices}!={'Top','Bottom'}
            or len(raw['library_choice']['remaining'])!=1):
        raise SetupRejected('Expected one visible top card and a native scry choice')
    top=next(a for a in choices if a['destination']=='Top')
    bottom=next(a for a in choices if a['destination']=='Bottom')
    with game.clone() as trial:
        r,shown=_resolve_draw(trial,raw,top,step)
        top_success=int(_develop(trial,r,family=='playing_to_outs',step))
    with game.clone() as trial:
        _,drawn=_resolve_draw(trial,raw,bottom,step)
    offset = i*len(setup.decks[0])
    used={o['id']-offset for o in raw['objects'] if o['owner']==actor}
    used.add(shown['id']-offset)
    unknown=defaultdict(list)
    for slot,name in enumerate(setup.decks[i]):
        if slot not in used:
            unknown[name].append(slot)
    total=sum(map(len,unknown.values()))
    if not total or total!=raw['players'][i]['library_count']-1:
        raise SetupRejected('Conditional library multiplicities disagree with native counts')
    slot=drawn['id']-offset
    hit=0
    for name,locations in unknown.items():
        # Replay the exact same prefix with this possible next card. Never
        # assign more weight to the card that was actually next on this seed.
        hypothetical=deepcopy(setup)
        deck=hypothetical.decks[i]
        donor=locations[0]
        deck[slot],deck[donor]=deck[donor],deck[slot]
        with replay_setup(runtime,hypothetical) as (trial,v):
            if v['actions'] != raw['actions'] or v['library_choice'] != raw['library_choice']:
                raise SetupRejected('Changing unknown library cards altered the acting scry prompt')
            after,card=_resolve_draw(trial,v,bottom,step)
            if card['name']!=name:
                raise SetupRejected('Counterfactual draw differed from the requested role')
            if _develop(trial,after,family=='playing_to_outs',step):
                hit+=len(locations)
    scores=[top_success*total if a==top else hit for a in choices]
    accepted=[a for a,value in zip(choices,scores) if value==max(scores)]
    action=select_action(raw,choices) if select_action else accepted[0]
    if action not in choices:
        raise ValueError('Action outside scry menu')
    if select_action:
        return dict(status='sampled',score=[scores[choices.index(action)]/total],witness=[action],native_outcome=None)
    labels=[dict(prefix=[],actor=actor,decision=raw['decision'],graded_actions=choices,accepted_actions=accepted)]
    return dict(status='verified',actor=actor,decision=raw['decision'],offered_actions=choices,
                accepted_actions=accepted,score=[max(scores)/total],action_scores=scores,denominator=total,
                witness=[action],labels=labels if len(accepted)<2 else [],nodes=nodes,
                categories=[a['destination'] for a in accepted],
                objective=('maximize probability of deploying a legal blocker for the incoming lethal attack'
                           if family=='playing_to_outs' else 'maximize probability of developing a creature this main phase'))
