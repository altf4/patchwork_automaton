"""Engine-graded hand disruption, draw races, reanimation and bounce targets."""
from __future__ import annotations

import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _CREATURES_BY_LAND, _setup_attack, apply_action, open_game, opening_decks
from .tactical_spells import _score, _target_card, solve_spell

FAMILIES = ('library_clock', 'hand_disruption', 'graveyard', 'bounce')
_DRAW = {'Combat Tutorial': 'Island', 'Cost of Brilliance': 'Swamp', 'Quick Study': 'Island', 'Divination': 'Island'}
_DISRUPTION = ('Pilfer', 'Duress')


def _pick(actions, *kinds):
    return next((a for k in kinds for a in actions if a['kind'] == k), None)


def _recipe(rng, family, seat, start):
    actor = f'P{seat}'
    if family == 'library_clock':
        spell = rng.choice(tuple(_DRAW))
        palettes = [['Island'], ['Island']]
        palettes[seat] = [_DRAW[spell]]
        hands = [[], []]
        hands[seat] = [spell]
        cost = 3
        # The starting seat skips its first draw. Set actual library sizes
        # independently so either player can be a draw step away from decking.
        target_turn = 2 * (cost - 1) + (1 if start == actor else 2)
        sizes = []
        for i in (0, 1):
            first = start == f'P{i}'
            turns = (target_turn + int(first)) // 2
            draws = turns - int(first)
            sizes.append(max(8, 7 + draws + rng.randrange(5)))
        return hands, palettes, sizes, spell, []
    spell = rng.choice(_DISRUPTION)
    hands = [[], []]
    palettes = [['Mountain'], ['Mountain']]
    palettes[seat] = ['Swamp']
    body = rng.choice(('Highborn Vampire', 'Hullcarver', 'Squirrelanoids'))
    hands[seat] = [spell, body]
    # The opponent can cast both spells next turn. Some hands have redundant
    # damage or creatures, others have a sweeper and a deployable threat.
    spells = ['Pyroclasm', rng.choice(('Divination', 'Lightning Strike',
                                      'Goblin Piker' if spell != 'Duress' else 'Shock'))]
    if spell != 'Duress' and rng.random() < .5:
        spells[0] = rng.choice(('Lightning Strike', 'Hill Giant', 'Swab Goblin'))
    if rng.random() < .25:
        spells.append(rng.choice(spells))
    hands[1-seat] = spells
    if 'Divination' in spells:
        palettes[1-seat].append('Island')
    return hands, palettes, [22,22], spell, [body]


def generate_zone_setup(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown zone family {family}')
    if family in ('graveyard', 'bounce'):
        return _generate_zone_targets(runtime, seed, family)
    rng = random.Random(seed)
    seat = rng.randrange(2)
    actor = f'P{seat}'
    start = rng.choice(('P0', 'P1'))
    hands, palettes, sizes, spell, bodies = _recipe(rng, family, seat, start)
    engine_seed = rng.getrandbits(64)
    setup = Setup(engine_seed, start, opening_decks(runtime, engine_seed, start, hands, palettes, size=sizes),
                  [], dict(family=family, source=spell, roles=sorted(sum(hands, []))))
    with open_game(runtime, setup) as (game, raw):
        for _ in range(480):
            if raw.get('outcome'):
                raise SetupRejected('Game ended before the zone decision')
            actions = raw['actions']
            by_id = {o['id']: o for o in raw['objects']}
            here = int(raw['actor'][1])
            mine = [o for o in by_id.values() if o['controller'] == raw['actor'] and o['zone'] == 'Battlefield']
            is_own_main = (raw['actor'] == raw['active'] and raw['decision'] == 'priority' and not raw['stack'])
            casts = [a for a in actions if a['kind'] == 'AnnounceCast']
            strategic = next((a for a in casts if by_id[a['card']]['name'] == spell), None)
            if (family == 'hand_disruption' and raw['actor'] == actor
                    and raw['decision'] == 'revealed_discard'
                    and _pick(actions, 'ChooseRevealedDiscard')):
                choices = [a for a in actions if a['kind'] != 'Concede']
                if len(choices) < 2:
                    raise SetupRejected('Fewer than two visible discard candidates')
                break
            move = None
            if is_own_main and raw['step'] == 'Main1':
                lands = [a for a in actions if a['kind'] == 'PlayLand']
                if lands:
                    owned = [o['name'] for o in mine]
                    move = min(lands, key=lambda a: owned.count(by_id[a['card']]['name']))
                if move is None:
                    move = next((a for a in casts if by_id[a['card']]['name'] in bodies),None)
            if is_own_main and raw['step'] == 'Main2' and raw['actor'] == actor and strategic:
                if family == 'library_clock':
                    break
                if not any(o['zone'] == 'Hand' and o['name'] in bodies for o in by_id.values()) and len(mine) >= 4:
                    move = strategic
            if raw['decision'] == 'pay_costs' and raw.get('payment_request'):
                move = AUTO_PAY
            if move is None:
                other = 'P1' if here == 0 else 'P0'
                move = next((a for a in actions if a['kind'] == 'ChooseTarget'
                             and a['target'] == {'Player': other}), None)
            move = move or _pick(actions,'Keep','FinishOpeningHand','FinishAttackers','FinishBlockers','Pass',
                                 'FinishTargets','Discard')
            if move is None:
                raise SetupRejected(f'Unsupported {family} setup at {raw["decision"]}: '
                                    + ','.join(sorted({a['kind'] for a in actions})))
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
        else:
            raise SetupRejected('Zone setup exceeded budget')
        sizes = [p['library_count'] for p in raw['players']]
        structure = f'{len(set(hands[1-seat]))} distinct threats'
        if family == 'library_clock':
            structure = 'even-libraries'
            if sizes[seat] != sizes[1-seat]:
                structure = 'short-own-library' if sizes[seat] < sizes[1-seat] else 'short-opposing-library'
        setup.tags.update(structure=structure, libraries=sizes)
    return setup


def solve_zone(game, raw, family, *, max_nodes=6000, select_action=None):
    if family not in FAMILIES:
        raise ValueError(f'Unknown zone family {family}')
    turn = raw['turn']
    if family == 'library_clock':
        # Include the next draw step of each player. In surviving nonterminal
        # lines the explicit objective values immediate card advantage.
        stop = lambda r: r['turn'] == turn + 2 and r['step'] == 'Main1'
        objective = 'survive both upcoming draw steps, then maximize cards and life'
        extras = {'DeclineTarget', 'Discard'}
    elif family in ('graveyard', 'bounce'):
        stop_turn = turn + int(family == 'graveyard')
        stop = lambda r: r['turn'] == stop_turn and r['step'] == 'Main2'
        objective = 'choose a zone-change target: survive combat, preserve cards, life, and usable power'
        extras = set()
    else:
        stop = lambda r: r['turn'] == turn + 1 and r['step'] == 'BeginCombat'
        objective = 'disrupt the strongest opposing first main: result, creatures and power, cards, life'
        extras = {'PlayLand','ChooseRevealedDiscard','ChooseHandCard','ChooseDiscard','Discard','DiscardCard','DeclineTarget',
                  'ChoosePermanent','ChooseEffect'}
    def score(view, actor):
        outcome, cards, life, hand = _score(view, actor)
        if view['outcome']:
            return outcome, 0, 0, 0
        if family == 'hand_disruption':
            power = sum((1 if o['controller'] == actor else -1) * (o['power'] + 1)
                        for o in view['objects'] if o['kinds'] & 1 and o['zone'] == 'Battlefield')
            return outcome, power, cards, life
        if family in ('graveyard','bounce'):
            power = sum((1 if o['controller'] == actor else -1) * o['power']
                        for o in view['objects'] if o['kinds'] & 1 and o['zone'] == 'Battlefield')
            return outcome, cards, life, power
        return outcome, cards, life, hand
    result = solve_spell(game,raw,max_nodes=max_nodes,stop=stop,score=score,objective=objective,
                         extra_action_kinds=extras,select_action=select_action)
    if result.get('status') == 'verified':
        objects = {obj['id']: obj for obj in raw['objects']}
        categories = set()
        for action in result['accepted_actions']:
            if family == 'bounce':
                target = objects[_target_card(action)]
                categories.add('return own creature' if target['controller'] == raw['actor']
                               else 'return opposing creature')
            elif family == 'graveyard':
                target = objects[_target_card(action)]
                categories.add('return flyer' if target['keywords'] & 1 else
                               'return reach creature' if target['keywords'] & 2 else 'return ground creature')
            elif family == 'hand_disruption':
                card = objects[action['object']['card']]
                categories.add('discard creature' if card['kinds'] & 1 else 'discard spell')
            else:
                categories.add('hold draw spell' if action['kind'] == 'Pass' else 'cast draw spell')
        result['categories'] = sorted(categories)
        if family == 'hand_disruption':
            # Teach only the current revealed prompt; memory belongs to the engine.
            result['labels'] = [row for row in result['labels'] if not row['prefix']]
    return result


_REANIMATE = {'Zombify': 'Swamp', 'Evil Reawakened': 'Swamp', 'Emerge from the Cocoon': 'Plains'}


def _generate_zone_targets(runtime, seed, family):
    """Reach genuine graveyard or bounce target menus with role-swapped boards."""
    rng = random.Random(seed)
    side = rng.randrange(2)
    other = 1 - side
    actor = f'P{side}'
    start = rng.choice(('P0','P1'))
    palettes = [[], []]
    bodies = [[], []]
    reactive = family == 'bounce' and bool(rng.randrange(2))
    if family == 'graveyard':
        spell = rng.choice(tuple(_REANIMATE))
        palettes[side] = [_REANIMATE[spell]]
        # Natural cleanup discards put two distinct targets in the graveyard.
        bodies[side] = [rng.choice(('Highborn Vampire','Hill Giant','Ordinary Bear')),
                        rng.choice(("Healer's Hawk",'Shrike Force','Leonin Skyhunter','Thornweald Archer'))]
    else:
        spell = rng.choice(('Unsummon','Bounce Off'))
        role_land = rng.choice(('Mountain','Swamp','Forest','Plains'))
        palettes[side] = ['Island',role_land]
        bodies[side] = rng.sample(_CREATURES_BY_LAND[role_land], k=rng.randint(1,2))
    opposed_land = 'Mountain' if reactive else rng.choice(tuple(_CREATURES_BY_LAND))
    palettes[other] = [opposed_land]
    bodies[other] = rng.sample(_CREATURES_BY_LAND[opposed_land],k=rng.randint(1,2))
    hands = [cards.copy() for cards in bodies]
    hands[side].append(spell)
    if reactive:
        hands[other].append('Lightning Strike')
    engine_seed = rng.getrandbits(64)
    decks = opening_decks(runtime,engine_seed,start,hands,palettes)
    setup = Setup(engine_seed,start,decks,[],dict(family=family,source=spell,
                  roles=sorted(sum(hands,[])), reactive=reactive))
    floors = [rng.choice((1,3,6,12,20)) for _ in range(2)]
    # Let the same response window sometimes arise under immediate lethal
    # pressure. Bouncing a doomed friendly can otherwise become a perfect cue.
    additional_combats = rng.choice((0, 0, 1, 2, 4, 6)) if reactive else 0
    if additional_combats:
        floors[side] = rng.choice((1, 2, 3))
    earliest_attack = None
    attack_turn = None
    cast_target_spell = False
    with open_game(runtime,setup) as (game,raw):
        for _ in range(680):
            if raw.get('outcome'):
                raise SetupRejected('Game ended before a zone target could be selected')
            actions = raw['actions']
            if cast_target_spell and raw['actor'] == actor and _pick(actions,'ChooseTarget'):
                if sum(a['kind'] == 'ChooseTarget' for a in actions) < 2:
                    raise SetupRejected('Fewer than two competing zone targets')
                break
            here = int(raw['actor'][1])
            by_id = {o['id']:o for o in raw['objects']}
            field = [o for o in by_id.values() if o['zone'] == 'Battlefield' and o['kinds'] & 1]
            mine = [o for o in field if o['controller'] == actor]
            opponent = [o for o in field if o['controller'] != actor]
            in_yard = [o for o in by_id.values() if o['owner'] == actor and o['zone'] == 'Graveyard' and o['kinds'] & 1]
            ready = (len(opponent) == len(bodies[other]) and
                     (len(in_yard) if family == 'graveyard' else len(mine)) == len(bodies[side]))
            strategic = next((a for a in actions if a['kind']=='AnnounceCast' and by_id[a['card']]['name']==spell),None)
            move = None
            if raw['decision'] == 'pay_costs' and raw.get('payment_request'):
                move = AUTO_PAY
            elif raw['decision'] == 'discard':
                candidates = [a for a in actions if a['kind'] == 'Discard']
                move = next((a for a in candidates if family=='graveyard' and here==side
                             and by_id[a['card']]['name'] in bodies[side]),None)
                move = move or next((a for a in candidates if by_id[a['card']]['name'] in BASIC_LANDS),None)
            elif raw['decision'] == 'priority':
                if raw['actor'] == raw['active'] and raw['step'] == 'Main1' and not raw['stack']:
                    lands = [a for a in actions if a['kind']=='PlayLand']
                    if lands and (family != 'graveyard' or here != side or len(in_yard)==len(bodies[side])):
                        existing = [o['name'] for o in by_id.values() if o['zone']=='Battlefield' and o['controller']==raw['actor']]
                        move = min(lands,key=lambda a: existing.count(by_id[a['card']]['name']))
                    if family != 'graveyard' or here != side:
                        move = move or next((a for a in actions if a['kind']=='AnnounceCast'
                                             and by_id[a['card']]['name'] in bodies[here]),None)
                if family=='graveyard' and ready and here==side and raw['step']=='Main2':
                    move = strategic
                if family=='bounce' and raw['turn']==attack_turn and raw['step']=='Attackers':
                    if reactive and here==other and not raw['stack']:
                        move = next((a for a in actions if a['kind']=='AnnounceCast'
                                     and by_id[a['card']]['name']=='Lightning Strike'),None)
                    if here==side and (bool(raw['stack']) if reactive else not raw['stack']):
                        move = strategic
                if move and move == strategic:
                    cast_target_spell = True
            elif raw['decision'] == 'attackers':
                if ready and family == 'bounce' and raw['active'] == f'P{other if reactive else side}':
                    if earliest_attack is None:
                        earliest_attack = raw['turn'] + 2 * additional_combats
                    if raw['turn'] >= earliest_attack and any(
                            not o['tapped'] and not o['summoning_sick'] for o in (opponent if reactive else mine)):
                        attack_turn = raw['turn']
                if attack_turn == raw['turn']:
                    move = _pick(actions,'Attack')
                elif ready or family == 'graveyard':
                    move = _setup_attack(raw,actions,floors[1-here])
            if move is None and reactive and here==other and _pick(actions,'ChooseTarget'):
                # Prefer a target the pending burn can actually save a bounce spell from.
                choices = [a for a in actions if a['kind']=='ChooseTarget' and _target_card(a) in {o['id'] for o in mine}]
                move = max(choices,key=lambda a: (by_id[_target_card(a)]['toughness']<=3,by_id[_target_card(a)]['power']),default=None)
            move = move or _pick(actions,'Keep','FinishOpeningHand','FinishAttackers','FinishBlockers','FinishTargets','Pass')
            if move is None:
                raise SetupRejected(f'Unsupported {family} setup menu {raw["decision"]}')
            setup.actions.append(move)
            raw=apply_action(game,raw,move)
        else:
            raise SetupRejected('Target setup exceeded its reachability budget')
        setup.tags.update(structure=('save-in-response' if reactive else 'clear-blocker') if family=='bounce'
                          else 'reanimation-before-return-attack',life=[p['life'] for p in raw['players']])
    return setup
