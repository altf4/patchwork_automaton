"""Creature commitment into a public sweeper and sequencing second-spell payoffs."""
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks
from .tactical_spells import _choose, _moves, _score, board, solve_spell

FAMILIES = ('sweeper_commitment', 'spell_batching')
_SWEEPER = 'The Echoverse Fulcrum'
_BODIES = {'Mountain': ('Goblin Piker', 'Swab Goblin', 'Brazen Scourge'),
           'Plains': ('Savannah Lions', "Bishop's Soldier", 'Brightblade Stoat'),
           'Island': ('Piranha Fly', 'Daring Thunder-Thief'),
           'Forest': ('Grizzly Bears', 'Bear Cub', 'Magnigoth Sentry')}
# These creatures replace a card or leave material after the visible sweeper.
_RESILIENT = {'Mountain': ('Harried Spearguard',),
              'Plains': ('Dwarven Castle Guard', 'Outlaw Medic'),
              'Island': ('Buzz Bots', 'Summit Sentinel'),
              'Forest': ('Pestbrood Sloth',)}
# Each pair costs two mana. A late-main window can afford one or both.
_PAIRS = {'Mountain': ('Goblin Piker', 'Swab Goblin'),
          'Plains': ("Bishop's Soldier", 'Leonin Skyhunter'),
          'Island': ('Piranha Fly', 'Kitesail Corsair')}
_PAYOFFS = {'Mountain': ('Devoted Duelist', 'Hearthborn Battler'),
            'Island': ('Illvoi Operative', 'Wingblade Disciple', 'Razzle-Dazzler'),
            'Plains': ('Sunstar Lightsmith',)}


def generate_commitment(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown commitment family {family}')
    rng = random.Random(seed)
    learner = rng.randrange(2)
    other = 1 - learner
    focal = f'P{learner}'
    colors = [rng.choice(tuple(_BODIES)) for _ in range(2)]
    deployed, held = [[], []], []
    first_spell = None
    first_cast = False
    if family == 'sweeper_commitment':
        color = colors[learner]
        # A haste creature can shorten the clock before the sorcery-speed sweep.
        held = [rng.choice(('Brazen Scourge', 'Raging Redcap') if color == 'Mountain' else _BODIES[color])]
        deployed[learner] = [rng.choice([c for c in _BODIES[color] if c != held[0]])]
        resilience = random.Random(f'sweeper-resilience-{seed}')
        if resilience.randrange(4) == 0:
            held = [resilience.choice(_RESILIENT[color])]
        deployed[other] = [_SWEEPER]
        if rng.randrange(3) == 0:
            deployed[other].append(rng.choice(_BODIES[colors[other]]))
        opponent_land_goal = rng.choice((3, 5, 6))
        root_step = rng.choice(('Main1', 'Main2'))
    else:
        color = colors[learner] = rng.choice(tuple(_PAIRS))
        payoff = rng.choice(_PAYOFFS[color])
        held = list(rng.sample(_PAIRS[color], 2))
        if rng.choice((False, True)):
            first_spell = {'Mountain':'Brazen Scourge', 'Plains':'Savannah Lions', 'Island':'Caelorna, Coral Tyrant'}[color]
            if rng.randrange(3) == 0:
                held.append(rng.choice(_PAIRS[color]))
        deployed[learner] = [payoff]
        if rng.randrange(2):
            deployed[other] = [rng.choice(_BODIES[colors[other]])]
        opponent_land_goal = 4
        root_step = 'Main2'
    hands = [list(cs) for cs in deployed]
    hands[learner].extend(held)
    if first_spell:
        hands[learner].append(first_spell)
    start = rng.choice(('P0', 'P1'))
    seed_engine = rng.getrandbits(64)
    setup = Setup(seed_engine, start, opening_decks(runtime, seed_engine, start, hands, colors), [],
                  dict(family=family, roles=hands, public_payoff=deployed[learner][0] if family=='spell_batching' else _SWEEPER))
    leftover = rng.choice((2, 2, 4))
    extra = rng.choice((1, 3, 5, 7))
    floor = rng.choice((1, 2, 4, 8, 20))
    ready_turn = None
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1100):
            if raw['outcome'] is not None:
                break
            actor = raw['actor']
            seat = int(actor[-1])
            menu = raw['actions']
            objects = {o['id']:o for o in raw['objects']}
            boards = [[o for o in raw['objects'] if o['zone']=='Battlefield' and o['controller']==f'P{i}'] for i in range(2)]
            lands = [o for o in boards[seat] if o['name'] in BASIC_LANDS]
            is_main = raw['decision'] == 'priority' and not raw['stack'] and actor == raw['active']
            due = ready_turn is not None and raw['turn'] >= ready_turn and actor == focal and actor == raw['active']
            if (is_main and not due and ready_turn is None and all(set(deployed[i]) <= {o['name'] for o in boards[i]}
                    for i in (0, 1)) and sum(o['name'] in BASIC_LANDS for o in boards[other]) >= opponent_land_goal
                    and sum(o['name'] in BASIC_LANDS for o in boards[learner]) >= (6 if first_spell else 4)):
                ready_turn = raw['turn'] + extra
            move = None
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif is_main:
                plays = [a for a in menu if a['kind']=='PlayLand']
                if plays and (seat == learner or len(lands) < opponent_land_goal):
                    move = plays[0]
                casts = [a for a in menu if a['kind']=='AnnounceCast']
                if due and raw['step'] == root_step and move is None and any(objects[a['card']]['name'] in held for a in casts):
                    return setup
                if due and first_spell and not first_cast and raw['step']=='Main1' and move is None:
                    move = next((a for a in casts if objects[a['card']]['name']==first_spell), None)
                    if move:
                        first_cast = True
                if due and family == 'spell_batching' and raw['step']=='Main1' and move is None:
                    if sum(not o['tapped'] for o in lands) > leftover:
                        move = next((a for a in menu if a['kind']=='TapMana'), None)
                if move is None:
                    move = next((a for a in casts if objects[a['card']]['name'] in deployed[seat]), None)
            elif raw['decision']=='attackers' and seat==learner:
                attacks = [a for a in menu if a['kind']=='Attack']
                marked = sum(objects[a['card']]['power'] for a in raw['attack_declarations'])
                move = next((a for a in attacks if objects[a['card']]['power'] + marked <= raw['players'][other]['life'] - floor), None)
            elif raw['decision'] in ('discard', 'effect_discard'):
                move = next((a for a in menu if a['kind'] in ('Discard','ChooseDiscard','ChooseHandCard','DiscardCard','EffectDiscard')
                             and (a.get('card') in objects and objects[a['card']]['name'] in BASIC_LANDS)), None)
            move = move or _choose(menu, 'Keep','FinishOpeningHand','FinishAttackers','FinishBlockers','Pass','FinishTargets')
            if move is None:
                raise SetupRejected(f'Unsupported commitment setup prompt {raw["decision"]}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
    raise SetupRejected('Commitment setup missed its legal main-phase decision')


def solve_commitment(game, raw, family, *, max_nodes=6000, select_action=None):
    actor = raw['actor']
    other = 'P1' if actor == 'P0' else 'P0'
    if raw['decision'] != 'priority' or raw['step'] not in ('Main1','Main2') or actor != raw['active'] or raw['stack']:
        return dict(status='ungraded', reason='missing empty main-phase window', nodes=0)
    # The classes admit only basic cards in the hidden opponent hand. The
    # sweeper and any second-spell payoff must be visible on the battlefield.
    if any(o['zone']=='Hand' and o['name'] not in BASIC_LANDS for o in game.observe(other)['objects']):
        return dict(status='ungraded', reason='opposing nonland in hand', nodes=0)
    permanents = [o for o in raw['objects'] if o['zone']=='Battlefield']
    if family == 'sweeper_commitment':
        if not any(o['name']==_SWEEPER and o['controller']==other for o in permanents):
            return dict(status='ungraded', reason='missing public sweeper', nodes=0)
        stop_turn = raw['turn'] + 1
    elif family == 'spell_batching':
        if not any(o['controller']==actor and any(o['name'] in options for options in _PAYOFFS.values()) for o in permanents):
            return dict(status='ungraded', reason='missing public second-spell payoff', nodes=0)
        stop_turn = raw['turn'] + 2
    else:
        raise ValueError(f'Unknown commitment family {family}')

    def rank(view, player):
        terminal, cards, life, _ = _score(view, player)
        if view['outcome']:
            return terminal, 0, 0, 0
        material = sum(o['power'] + o['toughness'] for o in board(view, player))
        material -= sum(o['power'] + o['toughness'] for o in board(view, other))
        return terminal, cards, material, life

    def moves(view, kinds):
        moves = _moves(view, kinds)
        # Every opponent draw is a basic land in this closed subgame. Only
        # omit their land drops when this seat has no spell or activated
        # ability for which playing a land could change the objective.
        if family == 'spell_batching' and view['actor'] == other and not any(
                o['controller'] == other and o['zone'] == 'Battlefield'
                and o['name'] not in BASIC_LANDS and o['name'] not in
                    {c for pool in _BODIES.values() for c in pool} for o in view['objects']):
            moves = [m for m in moves if m['kind'] != 'PlayLand']
        return moves

    def equivalent(view, move):
        # Identical basics in a monocolor hand have no distinguishing state.
        # The solver keeps each native object as a separate candidate.
        if move['kind'] == 'PlayLand':
            land = next(o for o in view['objects'] if o['id'] == move['card'])
            if land['name'] in BASIC_LANDS:
                return ('PlayLand', land['name'])
        if move['kind'] == 'AnnounceCast':
            source = next(o for o in view['objects'] if o['id'] == move['card'])
            return ('cast', source['name'], tuple((k, str(v)) for k, v in sorted(move.items()) if k != 'card'))
        return None

    return solve_spell(game, raw, max_nodes=max_nodes,
        stop=lambda view:view['turn']==stop_turn and view['step']=='BeginCombat',
        score=rank, objective=f'{family} through turn +{stop_turn-raw["turn"]} main phase: game outcome, cards, material, life',
        moves_fn=moves, equivalent=equivalent, extra_action_kinds={'PlayLand', 'ChooseOptional','ChooseTrigger','FinishQueue','Discard','ScryTop','ScryBottom','FinishScry'},
        select_action=select_action)
