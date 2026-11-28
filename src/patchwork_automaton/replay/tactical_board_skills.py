"""Native equipment allocation and player-versus-planeswalker combat drills."""
import random

from .tactical_setup import (
    AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _CREATURES_BY_LAND, _setup_attack,
    apply_action, open_game, opening_decks,
)
from .tactical_spells import _choose, _moves, board, solve_spell

FAMILIES = ('equipment', 'planeswalker')
# Casting plus equip mana. Each has equip {2}, so one more basic land
# after the committed equip cannot fund a second move before this combat.
_GEAR = {'Fireshrieker': 5, 'Basilisk Collar': 3, "Pirate's Cutlass": 5}
_WALKERS = {
    'Plains': ('Ajani, Caller of the Pride', 'Ajani, Outland Chaperone'),
    'Mountain': ('Chandra, Torch of Defiance', 'Chandra, Spark Hunter'),
    'Forest': ('Vivien Reid',),
}


def generate_board_skill(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown board family {family}')
    rng = random.Random(seed)
    seat = rng.randrange(2)
    other = 1 - seat
    side = f'P{seat}'
    equip = family == 'equipment'
    controller = seat if equip else other
    artifact_or_walker = rng.choice(tuple(_GEAR)) if equip else None
    lands = [rng.choice(tuple(_CREATURES_BY_LAND)) for _ in range(2)]
    if not equip:
        lands[other] = rng.choice(tuple(_WALKERS))
        artifact_or_walker = rng.choice(_WALKERS[lands[other]])
    hands = [[], []]
    # Two different recipients make an equip target meaningful. For a walker,
    # one or two attackers can split damage across two defending objects.
    hands[seat] = rng.sample(_CREATURES_BY_LAND[lands[seat]], rng.choice((1, 2)) if not equip else 2)
    hands[other] = rng.sample(_CREATURES_BY_LAND[lands[other]], rng.choice((0, 1)))
    bodies = [list(cards) for cards in hands]
    hands[controller].append(artifact_or_walker)
    start = rng.choice(('P0', 'P1'))
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [], dict(
        family=family, roles=hands, permanent=artifact_or_walker,
    ))
    target_turn = None
    floor = rng.choice((1, 2, 3, 5, 8, 13, 20))
    extra_turns = 2 * rng.randrange(4)
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1000):
            if raw.get('outcome') or raw['turn'] > 35:
                break
            opts = raw['actions']
            objects = {o['id']: o for o in raw['objects']}
            owner = int(raw['actor'][-1])
            attacker_lands = [o for o in objects.values() if o['zone'] == 'Battlefield'
                              and o['controller'] == side and o['name'] in BASIC_LANDS]
            established = all(len(board(raw, f'P{i}')) == len(bodies[i]) for i in range(2))
            permanent = next((o for o in objects.values() if o['name'] == artifact_or_walker
                              and o['zone'] == 'Battlefield'), None)
            if target_turn is None and established and (equip and len(attacker_lands) >= _GEAR[artifact_or_walker] or permanent):
                target_turn = raw['turn'] + 2 + int(raw['active'] != side) + extra_turns
            at_root_turn = raw['turn'] == target_turn
            if at_root_turn and not equip and raw['decision'] == 'attackers':
                if any(a['kind'] == 'AttackPlaneswalker' for a in opts):
                    return setup
            if at_root_turn and equip and raw['decision'] == 'targets':
                if sum(a['kind'] == 'ChooseTarget' for a in opts) >= 2:
                    return setup
            decision = raw['decision']
            if decision == 'pay_costs':
                move = AUTO_PAY
            elif decision == 'priority':
                can_land = not equip or owner != seat or len(attacker_lands) < _GEAR[artifact_or_walker]
                move = _choose(opts, 'PlayLand') if can_land else None
                cast = [a for a in opts if a['kind'] == 'AnnounceCast']
                if move is None:
                    move = next((a for a in cast if objects[a['card']]['name'] in bodies[owner]), None)
                if move is None and owner == controller and (not equip or at_root_turn):
                    move = next((a for a in cast if objects[a['card']]['name'] == artifact_or_walker), None)
                if move is None and equip and at_root_turn and owner == seat and permanent:
                    move = next((a for a in opts if a['kind'] == 'AnnounceActivate' and a['card'] == permanent['id']), None)
                move = move or _choose(opts, 'Pass')
            elif decision == 'attackers':
                move = _setup_attack(raw, opts, floor) if raw['active'] == side else None
                move = move or _choose(opts, 'FinishAttackers')
            elif decision == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard'
                             and objects[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishBlockers')
            if move is None:
                raise SetupRejected(f'Unsupported {family} setup decision {decision}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected(f'Could not reach the {family} decision')


def _equipment_moves(view, extra_action_kinds):
    moves = _moves(view, extra_action_kinds)
    if view['decision'] != 'priority':
        return moves
    # All three supported artifacts have only one equip ability costing {2}.
    # Only basic lands fund it, and no floating, conditional, or nonland mana
    # source occurs in the generated position. A bare AnnounceActivate proposal
    # can still be offered after every mana source was spent. With zero mana
    # even an available land drop yields at most one, so the attempt cannot
    # resolve before this combat. Other actions retain their normal grading.
    objects = {obj['id']: obj for obj in view['objects']}
    mana = sum(view['players'][int(view['actor'][1])]['mana'])
    mana += sum(not obj['tapped'] for obj in objects.values() if obj['zone'] == 'Battlefield'
                and obj['controller'] == view['actor'] and obj['name'] in BASIC_LANDS)
    if mana == 0:
        return [a for a in moves if not (a['kind'] == 'AnnounceActivate'
                and objects[a['card']]['name'] in _GEAR and a['ability'] == 0)]
    return moves


def solve_board_skill(family, game, raw, *, max_nodes=6000, select_action=None):
    if family not in FAMILIES:
        raise ValueError(f'Unknown board family {family}')
    actor = raw['actor']
    if family == 'equipment':
        if raw['decision'] != 'targets':
            return dict(status='ungraded', reason='missing_equipment_target_choice', nodes=0)
        objective = 'combat outcome, surviving creature power plus toughness, then life differential'
    else:
        if not any(a['kind'] == 'AttackPlaneswalker' for a in raw['actions']):
            return dict(status='ungraded', reason='missing_planeswalker_attack', nodes=0)
        objective = 'combat outcome, opposing planeswalkers eliminated, surviving creature material, then player damage'

    def score(view, player):
        result = view['outcome']
        if result is not None:
            return (0 if result == 'Draw' else 1 if result['Winner'] == player else -1, 0, 0, 0)
        survivors = [o for o in view['objects'] if o['zone'] == 'Battlefield']
        walkers = sum(bool(o['kinds'] & 64) and o['controller'] != player for o in survivors)
        material = sum((o['power'] + o['toughness']) * (1 if o['controller'] == player else -1)
                       for o in survivors if o['kinds'] & 1)
        i = int(player[-1])
        return 0, -walkers, material, view['players'][i]['life'] - view['players'][1 - i]['life']

    result = solve_spell(game, raw, max_nodes=max_nodes, stop=lambda v: v['step'] in ('EndCombat', 'Main2', 'End'),
                         extra_action_kinds={'AttackPlaneswalker'}, score=score,
                         moves_fn=_equipment_moves if family == 'equipment' else _moves,
                         objective=objective, select_action=select_action)
    if family == 'equipment' and result['status'] == 'verified' and 'accepted_actions' in result:
        entities = {o['id']: o for o in board(raw, actor)}
        recipients = [entities[a['target']['Card']] for a in result['accepted_actions']
                      if a.get('target', {}).get('Card') in entities]
        result['categories'] = sorted({'equip_flyer' if o['keywords'] & 1 else 'equip_ground' for o in recipients})
    return result
