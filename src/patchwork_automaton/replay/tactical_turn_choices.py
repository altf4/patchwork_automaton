"""Grade main-phase deployment and assignment of overlapping removal spells."""
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _setup_attack, apply_action, open_game, opening_decks
from .tactical_spells import _choose, _score, board, solve_spell


FAMILIES = ('combat_development', 'answer_allocation')
_BURN = ('Shock', 'Lightning Strike', 'Lightning Bolt')
_BROAD = ('Swords to Plowshares', 'Murder')
_SMALL = {'Mountain': ('Goblin Piker', 'Swab Goblin'), 'Plains': ('Savannah Lions', 'Leonin Skyhunter'),
          'Forest': ('Grizzly Bears', 'Bear Cub'), 'Island': ('Piranha Fly',)}
_LARGE = {'Forest': ('Magnigoth Sentry', 'Colossadactyl'), 'Mountain': ('Fire Elemental',)}
# All ordinary two-drops are cheap enough to compete with a trick on two
# untapped lands. The hasty body can compete with a trick on three.
_BODIES = {'Mountain': ('Goblin Piker', 'Swab Goblin'), 'Forest': ('Grizzly Bears', 'Bear Cub')}


def generate_turn_choice(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown turn choice {family}')
    rng = random.Random(seed)
    seat = rng.randrange(2)
    actor, other = f'P{seat}', f'P{1-seat}'
    active = actor if family == 'combat_development' else other
    start = rng.choice((actor, other))
    deployed, lands = [[], []], [[], []]
    if family == 'combat_development':
        color = rng.choice(('Mountain', 'Mountain', 'Forest'))
        haste = color == 'Mountain' and rng.choice((True, False))
        first, next_body = rng.sample(_BODIES[color], 2)
        if haste:
            next_body = 'Brazen Scourge'
        held = [next_body, rng.choice(('Sure Strike', 'Bulk Up') if color == 'Mountain' else
                                      ('Giant Growth', 'Titanic Growth'))]
        deployed[seat] = [first]
        blockers = rng.choice((('Forest', 'Ordinary Bear'), ('Mountain', 'Hill Giant'),
                               ('Forest', 'Magnigoth Sentry'), ('Forest', None)))
        if blockers[1]:
            deployed[1-seat].append(blockers[1])
        lands[seat], lands[1-seat] = [color], [blockers[0]]
        budget = 3 if haste else 2
        lord_rng = random.Random(f'development-eagle-{seed}')
        if lord_rng.randrange(4) == 0:
            deployed[seat] = [lord_rng.choice(('Piranha Fly', "Healer's Hawk", 'Leonin Skyhunter'))]
            held = ['Empyrean Eagle', 'Adamant Will']
            lands[seat], budget = ['Plains', 'Island'], 3
        attack_names = set()
    else:
        small_color = rng.choice(tuple(_SMALL))
        large_color = rng.choice(tuple(_LARGE))
        small = rng.choice(_SMALL[small_color])
        large = rng.choice(_LARGE[large_color])
        deployed[1-seat] = [small, large]
        lands[1-seat] = list(dict.fromkeys((small_color, large_color)))
        broad = rng.choice(_BROAD)
        held = [rng.choice(_BURN), broad]
        lands[seat] = ['Mountain', 'Plains' if broad == 'Swords to Plowshares' else 'Swamp']
        attack_names = set(rng.choice(((small,), (large,), (small, large))))
        budget = None
    hands = [list(cs) for cs in deployed]
    hands[seat].extend(held)
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [],
                  dict(family=family, roles=hands))
    target = rng.choice((15, 17, 19)) + int(active != start)
    floor = rng.choice((2, 6, 10, 20))
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1100):
            if raw.get('outcome') or raw['turn'] > target:
                break
            turn, mover, step, menu = raw['turn'], raw['actor'], raw['step'], raw['actions']
            objs = {o['id']: o for o in raw['objects']}
            controller = int(mover[-1])
            sources = [o for o in objs.values() if o['zone'] == 'Battlefield'
                       and o['controller'] == mover and o['name'] in BASIC_LANDS]
            available = sum(not o['tapped'] for o in sources)
            casts = [a for a in menu if a['kind'] == 'AnnounceCast']
            opts = {objs[a['card']]['name'] for a in casts}
            if (turn == target and mover == actor and raw['decision'] == 'priority' and not raw['stack']
                    and set(held) <= opts):
                development = (family == 'combat_development' and step == 'Main1' and available == budget
                               and not _choose(menu, 'PlayLand'))
                allocation = family == 'answer_allocation' and step == 'Blockers'
                deployed_ok = all({o['name'] for o in board(raw, f'P{i}')} == set(cs)
                                  for i, cs in enumerate(deployed))
                if (development or allocation) and deployed_ok:
                    setup.tags['window'] = step
                    setup.tags['life'] = [p['life'] for p in raw['players']]
                    return setup
            move = None
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'priority':
                if (turn == target and family == 'combat_development' and mover == actor and
                        step in ('Upkeep', 'Draw') and available > budget - 1):
                    taps = [a for a in menu if a['kind'] == 'TapMana']
                    move = max(taps, key=lambda a: sum(not o['tapped'] and o['name'] == objs[a['card']]['name']
                                                       for o in sources), default=None)
                plays = [a for a in menu if a['kind'] == 'PlayLand']
                if plays and move is None:
                    move = min(plays, key=lambda a: sum(o['name'] == objs[a['card']]['name'] for o in sources))
                if move is None:
                    move = next((a for a in casts if objs[a['card']]['name'] in deployed[controller]), None)
            elif raw['decision'] == 'attackers':
                if turn == target and family == 'answer_allocation':
                    move = next((a for a in menu if a['kind'] == 'Attack' and objs[a['card']]['name'] in attack_names), None)
                elif turn < target and mover == active:
                    # Fire Elemental also has plain combat text; unlike the
                    # reviewed _setup_attack pool it is not a shared combat role.
                    choices = [a for a in menu if a['kind'] == 'Attack' and objs[a['card']]['name'] != 'Fire Elemental']
                    move = _setup_attack(raw, choices, floor)
            elif raw['decision'] == 'discard':
                move = next((a for a in menu if a['kind'] == 'Discard' and objs[a['card']]['name'] in BASIC_LANDS), None)
            move = move or _choose(menu, 'Pass', 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers')
            if move is None:
                raise SetupRejected(f'Unsupported {family} preparation prompt {raw["decision"]}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected(f'Could not reach {family} window with both spells available')


def solve_turn_choice(family, game, raw, *, max_nodes=6000, select_action=None):
    if family not in FAMILIES:
        raise ValueError(f'Unknown turn choice {family}')
    actor = raw['actor']
    seat = int(actor[-1])
    other = f'P{1-seat}'
    if any(o['zone'] == 'Hand' and o['name'] not in BASIC_LANDS for o in game.observe(other)['objects']):
        return dict(status='ungraded', reason='unknown opposing nonland in hand', nodes=0)
    if family == 'combat_development':
        if raw['step'] != 'Main1' or actor != raw['active'] or _choose(raw['actions'], 'PlayLand'):
            return dict(status='ungraded', reason='first main after the land drop required', nodes=0)
        permanent_stats = {o['name']: o['power'] + o['toughness'] for o in raw['objects']
                           if o['kinds'] & 1 and o.get('power') is not None and o.get('toughness') is not None}
        def score(view, player):
            terminal, _, life, hand = _score(view, player)
            if view['outcome']:
                return terminal, 0, 0, 0
            material = sum(permanent_stats[o['name']] * (1 if o['controller'] == player else -1)
                           for o in view['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1)
            return terminal, material, life, hand
        stop = lambda v: v['step'] == 'End'
        objective = 'end of second main: game result, surviving printed creature stats, life difference, then hands'
    else:
        if raw['step'] != 'Blockers' or actor == raw['active'] or not any(o['attacking'] for o in board(raw, other)):
            return dict(status='ungraded', reason='opposing attack required after blockers', nodes=0)
        def score(view, player):
            terminal, _, _, hand = _score(view, player)
            if view['outcome']:
                return terminal, 0, 0, 0, 0
            stats = sum(o['power'] + o['toughness'] for o in board(view, other))
            return terminal, view['players'][seat]['life'], hand, -stats, -view['players'][1-seat]['life']
        stop = lambda v: v['step'] in ('EndCombat', 'Main2')
        objective = 'through combat damage: game result, own life, conserve cards, opposing creature material, opposing life'
    result = solve_spell(game, raw, max_nodes=max_nodes, select_action=select_action,
                         stop=stop, score=score, objective=objective)
    if result['status'] == 'verified':
        names = {o['id']: o['name'] for o in raw['objects']}
        def category(a):
            if a['kind'] != 'AnnounceCast':
                return a['kind']
            name = names[a['card']]
            if family == 'answer_allocation':
                return 'use_burn' if name in _BURN else 'use_flexible_answer'
            return 'develop' if name in permanent_stats else 'pump'
        result['categories'] = sorted({category(a) for a in result['accepted_actions']})
    return result
