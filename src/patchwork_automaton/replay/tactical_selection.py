"""Grade a native scry across every possible unseen next card, by multiplicity."""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import re
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, replay_setup, setup_choice
from .tactical_spells import _choose, _target_card, board
from .tactical_card_roles import LANDS, creature_names, named_card
from .tactical_standard_pool import standard_role_cards

FAMILIES = ('card_selection', 'playing_to_outs')

@lru_cache(maxsize=1)
def selection_spells():
    """Map ordinary Standard sources to the next draw and any setup target."""
    cantrip = re.compile(r'^(?:tap up to one target creature\. )?(?:scry|surveil) 1[.,] (?:then )?draw a card\.(?: flashback [^.]*)?$')
    end_step = re.compile(r'^(.*?)\. (?:scry|surveil) 1\.$')
    result = []
    for card in standard_role_cards():
        if not card.ordinary_cost or card.layout != 'normal' or card.mana_value > 5:
            continue
        text = ' '.join(re.sub(r'\([^()]*\)', '', card.oracle_text).lower().split())
        if any(t in card.type_line for t in ('Sorcery', 'Instant')) and cantrip.fullmatch(text):
            result.append((card, 'as_spell_resolves'))
        elif 'Instant' in card.type_line and (match := end_step.fullmatch(text)):
            effect = match[1]
            if effect.startswith('target creature gets ') and effect.endswith('until end of turn'):
                result.append((card, 'end_step_pump'))
            elif (effect.startswith(('destroy target ', 'return target ', 'target creature\'s owner puts ',
                                     "target artifact or creature's owner puts ", "target nonland permanent's owner puts "))
                    or re.search(r'deals? \d+ damage to target creature$', effect)):
                result.append((card, 'end_step_removal'))
    return tuple(result)


def generate_selection(runtime, seed, family):
    rng = random.Random(seed)
    i = rng.randrange(2)
    actor = f'P{i}'
    foe = f'P{1-i}'
    spell, mode = rng.choice(selection_spells())
    ordinary_draw = mode != 'as_spell_resolves'
    color = rng.choice(LANDS)
    enemy_land = rng.choice(LANDS)
    palette = list(dict.fromkeys((*spell.lands, color)))
    # Keep the unseen draw domain small enough to prove every possible draw,
    # while substituting different actual cards in these roles on every seed.
    bodies = sorted({name for land in palette for name in creature_names(land, min_power=1, max_cost=4)})
    # Library branches remain closed after drawing the card. Cycling, flashback
    # and other optional draw engines would introduce another unseen draw.
    def eligible(name):
        card = named_card(name)
        text = card.oracle_text.lower()
        if card.combat_profile == 'casting or hand ability':
            return 'cycling' not in text and 'discard' not in text
        if card.combat_profile == 'resolved entry':
            return 'enters tapped' in text and 'when' not in text
        return card.combat_profile == 'intrinsic'
    bodies = [n for n in bodies if eligible(n)]
    cheap = [n for n in bodies if named_card(n).mana_value <= 2]
    first = rng.choice(cheap or bodies)
    library_bodies = [first, *rng.sample([n for n in bodies if n != first], min(len(bodies)-1, rng.randint(2,5)))]
    hands, lands = [[], []], [[], []]
    lands[i], lands[1-i] = palette, enemy_land
    hands[i] = [spell.name] + ([rng.choice(library_bodies)] if rng.randrange(3) == 0 else [])
    threat = None
    target = None
    if family == 'playing_to_outs' or mode == 'end_step_pump':
        threats = creature_names(enemy_land, min_power=2, max_power=6, max_cost=5,
                                 exclude=('defender', 'double strike', 'lifelink', 'menace', 'trample', 'hexproof'))
        threat = rng.choice([n for n in threats if eligible(n)])
        hands[1-i].append(threat)
    if mode == 'end_step_pump':
        target = threat
    elif mode == 'end_step_removal':
        # The spell resolves on a second opposing creature. The lethal attacker
        # remains for the next combat. A bounced body has no haste or entry
        # interaction and cannot join that attack if recast.
        targets = creature_names(enemy_land, min_cost=3, max_cost=5, max_toughness=4,
                                 exclude=('hexproof', 'indestructible', 'haste', 'flash'))
        options = [n for n in targets if n != threat and eligible(n)]
        if not options:
            raise SetupRejected('No matching end-step removal target')
        target = rng.choice(options)
        if (threat and 'whenever you cast' in named_card(threat).oracle_text.lower() and
                ('return target' in spell.oracle_text.lower() or 'owner puts' in spell.oracle_text.lower())):
            raise SetupRejected('Recasting a returned creature could alter the incoming threat')
        hands[1-i].append(target)
    starting = rng.choice((actor,foe))
    decks = opening_decks(runtime,seed,starting,hands,lands,size=48)
    setup = Setup(seed,starting,decks,[],dict(family=family, roles=hands, selection_source=spell.name, draw_window=mode))
    target_lands = spell.mana_value + rng.randrange(3) + int(family == 'playing_to_outs')
    # Preserve the one-draw objective even if this source has flashback. There
    # can be one more land drop between resolving it and casting the creature.
    flashback = re.search(r'(?im)^flashback ((?:\{[0-9WUBRG]+\})+)', spell.oracle_text)
    if flashback:
        cost = sum(int(p) if p.isdigit() else 1 for p in re.findall(r'\{([^}]+)\}', flashback[1]))
        target_lands = min(target_lands, spell.mana_value + cost - 2)
    with open_game(runtime,setup) as (game,r):
        for _ in range(1050):
            if r['outcome']:
                break
            opposing = board(r,foe)
            threat_body = next((o for o in opposing if o['name'] == threat), None)
            lethal = threat_body is not None and threat_body['power'] >= r['players'][i]['life']
            if r['actor']==actor and r['decision']=='library_choice':
                resolving = (r.get('resolving') or {}).get('source', {})
                if resolving.get('card') == spell.name:
                    if family == 'playing_to_outs' and (len(opposing) != 1 or not lethal):
                        raise SetupRejected('Selection no longer faces a single lethal attacker')
                    # Shape the remaining library only after locating its native
                    # slots. Earlier draws stay unchanged; the replayable deck
                    # now has examples with promising and unpromising top cards.
                    offset = i * len(decks[0])
                    top = r['library_choice']['remaining'][0]['id'] - offset
                    used = {o['id']-offset for o in r['objects'] if o['owner'] == actor}
                    unknown = sorted(set(range(len(decks[i]))) - used - {top})
                    slots = rng.sample(unknown, min(len(unknown), rng.randint(8, 21)))
                    for j, slot in enumerate(slots):
                        decks[i][slot] = library_bodies[j] if j < len(library_bodies) else rng.choice(library_bodies)
                    if rng.randrange(2):
                        decks[i][top] = rng.choice(library_bodies) if rng.randrange(3) == 0 else first
                    setup.tags['library_roles'] = library_bodies
                    return setup
            acts = r['actions']
            objs = {o['id']:o for o in r['objects']}
            own = r['actor']==actor
            if r['decision']=='pay_costs':
                a = AUTO_PAY
            elif (ordinary_draw and own and r['decision']=='priority' and r['step']=='End'
                  and r['active']==foe and any(o['name']==target for o in opposing)
                  and (family=='card_selection' or lethal) and not r['stack']):
                a = next((m for m in acts if m['kind']=='AnnounceCast' and objs[m['card']]['name']==spell.name), None)
                a = a or _choose(acts,'Pass')
            elif r['decision']=='priority' and r['step']=='Main1' and r['active']==r['actor']:
                played = [o['name'] for o in objs.values() if o['zone']=='Battlefield' and o['controller']==r['actor']
                          and o['name'] in BASIC_LANDS]
                a = None
                if not ordinary_draw and own and len(played)>=target_lands and (family=='card_selection' or lethal):
                    a = next((a for a in acts if a['kind']=='AnnounceCast' and objs[a['card']]['name']==spell.name), None)
                if a is None and (not own or len(played)<target_lands):
                    candidates = [a for a in acts if a['kind']=='PlayLand']
                    a = min(candidates, key=lambda m: played.count(objs[m['card']]['name']), default=None)
                if a is None and not own:
                    a = _choose(acts,'AnnounceCast')
                a = a or _choose(acts,'Pass')
            elif r['decision']=='targets' and own:
                a = next((m for m in acts if m['kind']=='ChooseTarget' and _target_card(m) in objs
                          and objs[_target_card(m)]['name']==target), None)
                a = a or _choose(acts,'FinishTargets') or setup_choice(r)
            elif r['decision']=='attackers' and r['actor']==foe and family=='playing_to_outs':
                a = next((a for a in acts if a['kind']=='Attack' and objs[a['card']]['name']==threat and
                          objs[a['card']]['power']<r['players'][i]['life']),None) or _choose(acts,'FinishAttackers')
            else:
                discards = [a for a in acts if a['kind']=='Discard' and objs[a['card']]['name']!=spell.name]
                # Discard redundant copies first. Keep the source of the puzzle.
                a = (discards[0] if discards else _choose(acts,'Keep','FinishOpeningHand','Pass','FinishAttackers','FinishBlockers'))
            a = a or setup_choice(r)
            if a is None:
                raise SetupRejected(f'Unsupported scry setup {r["decision"]}')
            setup.actions.append(a)
            r=apply_action(game,r,a)
    raise SetupRejected('Scry decision unreachable')


def _resolve_draw(game, view, choice, step):
    actor = view['actor']
    old = {o['id'] for o in view['objects'] if o['zone']=='Hand' and o['owner']==actor}
    r=step(game,view,choice)
    ordinary_draw = view['step'] == 'End' and view['active'] != actor
    for _ in range(64):
        at_main = r['step'] == 'Main1' and r['active'] == actor
        if (r['decision']=='priority' and r['actor']==actor and not r['stack'] and not r.get('resolving')
                and (not ordinary_draw or at_main)):
            new = [o for o in r['objects'] if o['zone']=='Hand' and o['owner']==actor and o['id'] not in old]
            if len(new)!=1:
                raise SetupRejected('Expected exactly one newly drawn card')
            return r, new[0]
        a=_choose(r['actions'],'Pass')
        if ordinary_draw and r['decision'] == 'discard' and r['actor'] != actor:
            objects = {o['id']:o for o in r['objects']}
            a = next((m for m in r['actions'] if m['kind']=='Discard' and
                      objects[m['card']]['name'] in BASIC_LANDS), None)
        if a is None:
            break
        r=step(game,r,a)
    raise SetupRejected('Selection spell did not resolve through ordinary priority')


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
            for cast in (a for a in r['actions'] if a['kind']=='AnnounceCast' and by_id[a['card']]['kinds'] & 1):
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
    destinations = {a.get('destination') for a in choices}
    if (len(choices)!=2 or destinations not in ({'Top','Bottom'}, {'Top','Graveyard'})
            or len(raw['library_choice']['remaining'])!=1):
        raise SetupRejected('Expected one visible top card and a native scry choice')
    top=next(a for a in choices if a['destination']=='Top')
    bottom=next(a for a in choices if a['destination']!='Top')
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
    objective = ('maximize probability of deploying a legal blocker for the incoming lethal attack'
                 if family=='playing_to_outs' else 'maximize probability of developing a creature this main phase')
    if raw['step'] == 'End':
        objective = ('maximize probability of deploying a legal blocker after your next ordinary draw'
                     if family == 'playing_to_outs' else
                     'maximize probability of developing a creature in your next first main phase after the ordinary draw')
    return dict(status='verified',actor=actor,decision=raw['decision'],offered_actions=choices,
                accepted_actions=accepted,score=[max(scores)/total],action_scores=scores,denominator=total,
                witness=[action],labels=labels if len(accepted)<2 else [],nodes=nodes,
                categories=[a['destination'] for a in accepted],
                objective=objective)
