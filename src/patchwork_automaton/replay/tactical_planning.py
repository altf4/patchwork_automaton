"""Native drills for land development, sequencing a payoff, and accelerating mana."""
import random

from .tactical_card_roles import LANDS, MANA, choose_card, creature_names, role_cards
from .tactical_setup import (
    AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, setup_choice,
)
from .tactical_spells import _choose, _moves, _score, board, solve_spell

FAMILIES = ('land_sequencing', 'landfall', 'ramp', 'life_resource')


def generate_planning(runtime, seed, family):
    rng = random.Random(seed)
    i = rng.randrange(2)
    actor = f'P{i}'
    start = rng.choice(('P0', 'P1'))
    enemy_land = rng.choice(LANDS)
    body = rng.choice(creature_names(enemy_land, max_cost=5))
    target_lands = 0
    if family == 'landfall':
        source = choose_card(rng, 'landfall', min_cost=1, max_cost=6)
        palette = list(source.lands) or [rng.choice(LANDS)]
        target_lands = source.mana_value - rng.randrange(2)
        hand = [source.name]
        roles = dict(landfall_payoff=source.name)
    elif family == 'land_sequencing':
        land = rng.choice(LANDS)
        symbol = next(pip for pip, basic in MANA.items() if land == basic)
        # Match the mana ability, including dual lands. Arrival is checked
        # by RustMage and conditional tapped lands can create different lines.
        taplands = [c.name for c in role_cards('tapland') if any(
            'add ' in line.lower() and '{' + symbol + '}' in line for line in c.oracle_text.splitlines())]
        palette = [land]
        payoff = rng.choice(creature_names(land, min_cost=1, max_cost=5))
        target_lands = rng.randrange(4)
        hand = [payoff, rng.choice(taplands)]
        roles = dict(development_payoff=payoff, tapped_land=hand[1])
    elif family == 'ramp':
        source = choose_card(rng, 'mana_creature', min_cost=1, max_cost=3)
        land = rng.choice(source.lands or LANDS)
        palette = list(source.lands) or [land]
        target_lands = max(source.mana_value, rng.choice((2, 3)))
        hand = [source.name, rng.choice(creature_names(land, min_cost=1, max_cost=target_lands)),
                rng.choice(creature_names(land, min_cost=target_lands+1, max_cost=target_lands+3))]
        roles = dict(mana_creature=source.name, development_payoff=hand[2])
    elif family == 'life_resource':
        source = choose_card(rng, 'life_draw', min_cost=1, max_cost=5)
        land = rng.choice(source.lands or LANDS)
        palette = list(source.lands) or [land]
        target_lands = source.mana_value
        hand = [source.name, rng.choice(creature_names(land, max_cost=max(2, target_lands)))]
        roles = dict(source=source.name)
    else:
        raise ValueError(f'Unknown planning family {family}')
    hands = [[], []]
    lands = [[], []]
    hands[i], lands[i] = hand, palette
    hands[1-i] = [body] if family in ('ramp', 'life_resource') or target_lands >= 3 else []
    lands[1-i] = enemy_land
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands),
                  [], dict(family=family, roles=hands, **roles))
    needs_pressure = family in ('ramp', 'life_resource')
    wait_turns = rng.choice((0, 2, 4, 6))
    starting_life_floor = rng.choice((1, 3, 6, 12, 20))
    enemy_ready = None
    with open_game(runtime, setup) as (game, raw):
        for _ in range(800):
            if raw['outcome'] is not None:
                break
            menu = raw['actions']
            objects = {o['id']: o for o in raw['objects']}
            main = (raw['decision'] == 'priority' and raw['actor'] == raw['active']
                    and raw['step'] in ('Main1', 'Main2') and not raw['stack'])
            own = raw['actor'] == actor
            lands_now = sum(o['zone'] == 'Battlefield' and o['controller'] == actor
                            and o['name'] in BASIC_LANDS for o in objects.values())
            if enemy_ready is None and board(raw, f'P{1-i}'):
                enemy_ready = raw['turn']
            enemy_established = enemy_ready is not None and raw['turn'] >= enemy_ready + wait_turns
            if main and own and lands_now == target_lands:
                landing = _choose(menu, 'PlayLand') is not None
                if needs_pressure and enemy_established and raw['step'] == 'Main2' and not landing:
                    return setup
                if not needs_pressure and raw['step'] == 'Main1' and landing:
                    return setup
            land_limit = target_lands - int(needs_pressure and not enemy_established)
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif main:
                sources = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield'
                           and o['controller'] == raw['actor'] and o['name'] in BASIC_LANDS]
                plays = [a for a in menu if a['kind'] == 'PlayLand' and objects[a['card']]['name'] in BASIC_LANDS]
                move = min(plays, key=lambda a: sources.count(objects[a['card']]['name']), default=None
                           ) if not own or lands_now < land_limit else None
                if move is None and not own:
                    move = next((a for a in menu if a['kind'] == 'AnnounceCast'
                                 and objects[a['card']]['name'] == body), None)
                move = move or _choose(menu, 'Pass')
            elif raw['decision'] == 'attackers' and not own and family in ('ramp','life_resource'):
                available = raw['players'][i]['life'] - starting_life_floor
                move = next((a for a in menu if a['kind'] == 'Attack'
                             and objects[a['card']]['power'] <= available), None)
                move = move or _choose(menu, 'FinishAttackers')
            else:
                move = _choose(menu, 'Keep','FinishOpeningHand','Pass','FinishAttackers','FinishBlockers','Discard')
            move = move or setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported planning setup {raw["decision"]}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
    raise SetupRejected('Planning root unreachable')


def solve_planning(game, raw, family, *, max_nodes=6000, select_action=None):
    if raw['decision'] != 'priority' or raw['actor'] != raw['active'] or raw['step'] not in ('Main1', 'Main2'):
        return dict(status='ungraded', reason='planning requires active precombat priority', nodes=0)
    actor = raw['actor']
    other = 'P1' if actor == 'P0' else 'P0'
    if any(o['zone'] == 'Hand' and o['name'] not in BASIC_LANDS for o in game.observe(other)['objects']):
        return dict(status='ungraded', reason='opposing nonland remains hidden', nodes=0)
    next_turn = raw['turn'] + (2 if family == 'ramp' else 1 if family == 'life_resource' else 0)
    end = 'Main2' if family == 'life_resource' else 'BeginCombat'
    def stop(view):
        return view['turn'] == next_turn and view['step'] == end

    def score(view, player):
        terminal, cards, life, _ = _score(view, player)
        if view['outcome']:
            return terminal, 0, 0, 0
        material = sum((1 if o['controller'] == player else -1) * (o['power'] + o['toughness'])
                       for o in view['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1)
        if family == 'life_resource':
            return terminal, cards, life, material
        return terminal, material, life, cards

    def equivalent(view, action):
        if action['kind'] in ('PlayLand', 'Discard'):
            name = next((o['name'] for o in view['objects'] if o['id'] == action['card']), None)
            if name in BASIC_LANDS:
                return action['kind'], name
        return None

    def choices(view, extra):
        if view['actor'] != actor:
            extra = extra - {'PlayLand'}
        return _moves(view, extra)

    kwargs = dict(stop=stop, score=score, equivalent=equivalent, moves_fn=choices,
                  extra_action_kinds={'PlayLand','Discard','ChooseTrigger','FinishTargets','ChooseEffect',
                                      'KeepTop','PutBottom','FinishScry','ScryTop','ScryBottom'},
                  objective=f'{family} to {end} on turn +{next_turn - raw["turn"]}: ' +
                            ('result, cards, life, material' if family == 'life_resource'
                             else 'result, creature material, life, cards'))
    if select_action is not None:
        kwargs['select_action'] = select_action
    return solve_spell(game, raw, max_nodes=max_nodes, **kwargs)
