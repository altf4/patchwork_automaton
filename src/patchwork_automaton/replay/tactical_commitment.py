"""Creature commitment into a public sweeper and sequencing second-spell payoffs."""
from functools import lru_cache
import random
import re

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, setup_choice
from .tactical_card_roles import LANDS, choose_card, creature_names, mana_sources, named_card, role_cards
from .tactical_spells import legacy_menu, _choose, _moves, _score, board, solve_spell

FAMILIES = ('sweeper_commitment', 'spell_batching')
@lru_cache(maxsize=None)
def _public_sweepers():
    # A sweep available from a public permanent must activate from the field.
    return tuple(c for c in role_cards('public_sweeper') if any(
        ':' in line and 'discard this card' not in line.lower() and
        re.search(r'destroy all creatures|exile all creatures|damage to each creature', line.split(':', 1)[-1].lower())
        for line in c.oracle_text.splitlines()))


@lru_cache(maxsize=1)
def _held_sweepers():
    # A single edict leaves the owner's marginal creature alive whenever
    # they can sacrifice another permanent. Require an actual mass effect.
    return tuple(c for c in role_cards('sweeper') if c.mana_value <= 6 and
                 re.search(r'(?:destroy|exile) all creatures|damage to (?:all|each) creatures?|all creatures get -',
                           c.oracle_text.lower()))


@lru_cache(maxsize=None)
def _names(role):
    return frozenset(c.name for c in role_cards(role))


@lru_cache(maxsize=1)
def _land_independent():
    # Archived positions can contain the classic vanilla test creatures.
    from .tactical_setup import LEGACY_COMBAT_CREATURES
    return LEGACY_COMBAT_CREATURES | frozenset(creature_names())


def generate_commitment(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown commitment family {family}')
    rng = random.Random(seed)
    learner = rng.randrange(2)
    other = 1 - learner
    focal = f'P{learner}'
    colors = [rng.choice(LANDS) for _ in range(2)]
    deployed, held = [[], []], []
    first_spell = None
    first_cast = False
    color = colors[learner]
    body_pool = creature_names(color, max_cost=4)
    if family == 'sweeper_commitment':
        held = [rng.choice(body_pool)]
        deployed[learner] = [rng.choice([c for c in body_pool if c != held[0]])]
        if rng.randrange(4) == 0:
            held = [choose_card(rng, 'resilient', max_cost=5).name]
        if rng.randrange(2):
            # The opponent's public permanent threatens a sweep next main.
            sweeper = rng.choice(_public_sweepers()).name
            deployed[other] = [sweeper]
            opponent_land_goal = rng.choice((3, 5, 6))
        else:
            # With the sweep in our own visible hand there is also the option
            # to clear their board first, and only then deploy the new threat.
            sweeper = rng.choice(_held_sweepers()).name
            held.append(sweeper)
            deployed[other] = list(rng.sample(creature_names(colors[other], max_cost=4), rng.randint(1, 2)))
            opponent_land_goal = 4
        if rng.randrange(3) == 0:
            deployed[other].append(rng.choice(creature_names(colors[other], max_cost=4)))
        root_step = rng.choice(('Main1', 'Main2'))
        public_payoff = sweeper
    else:
        options = [c for c in role_cards('second_spell') if 'Creature' in c.type_line and c.mana_value <= 5]
        payoff = rng.choice(options)
        color = rng.choice(payoff.lands or LANDS)
        pairs = creature_names(color, min_cost=2, max_cost=2)
        if rng.randrange(4):
            # Focus this proposal on the payoff and the choice of when to cast.
            # A quarter retains the full two-drop pool, including entry effects.
            pairs = tuple(name for name in pairs if named_card(name).combat_profile in
                          ('intrinsic', 'casting or hand ability'))
        held = list(rng.sample(pairs, 2))
        if rng.randrange(2):
            first_spell = rng.choice(creature_names(color, max_cost=1) or creature_names(color, max_cost=2))
            if rng.randrange(3) == 0:
                held.append(rng.choice(pairs))
        deployed[learner] = [payoff.name]
        if rng.randrange(2):
            deployed[other] = [rng.choice(creature_names(colors[other], max_cost=4))]
        opponent_land_goal = 4
        root_step = 'Main2'
        public_payoff = payoff.name
    hands = [list(cs) for cs in deployed]
    hands[learner].extend(held)
    if first_spell:
        hands[learner].append(first_spell)
    start = rng.choice(('P0', 'P1'))
    seed_engine = rng.getrandbits(64)
    sources = [mana_sources(hand, fallback=colors[i]) for i, hand in enumerate(hands)]
    setup = Setup(seed_engine, start, opening_decks(runtime, seed_engine, start, hands, sources), [],
                  dict(family=family, roles=hands, public_payoff=public_payoff))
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
                    move = min(plays, key=lambda a: sum(o['name'] == objects[a['card']]['name'] for o in lands))
                casts = [a for a in menu if a['kind']=='AnnounceCast']
                available = {objects[a['card']]['name'] for a in casts}
                if due and raw['step'] == root_step and move is None and available.intersection(held):
                    if family != 'sweeper_commitment' or public_payoff not in held or set(held) <= available:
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
            move = move or _choose(menu, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass',
                                   'FinishTargets', 'ChooseTarget', 'PutTrigger', 'FinishQueue', 'ScryTop', 'FinishScry')
            move = move or setup_choice(raw)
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
        enemy_sweeper = any(o['name'] in {c.name for c in _public_sweepers()} and o['controller'] == other
                            for o in permanents)
        held_sweeper = any(o['zone'] == 'Hand' and o['owner'] == actor and o['name'] in {c.name for c in _held_sweepers()}
                           for o in raw['objects'])
        if not (enemy_sweeper or held_sweeper):
            return dict(status='ungraded', reason='missing visible sweeper', nodes=0)
        stop_turn = raw['turn'] + 1
    elif family == 'spell_batching':
        if not any(o['controller']==actor and o['name'] in _names('second_spell') for o in permanents):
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
        if legacy_menu() and family == 'spell_batching' and view['actor'] == other and not any(
                o['controller'] == other and o['zone'] == 'Battlefield'
                and o['name'] not in BASIC_LANDS and o['name'] not in _land_independent()
                for o in view['objects']):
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
        moves_fn=moves, equivalent=equivalent, extra_action_kinds={'PlayLand', 'ChooseOptional','ChooseTrigger','PutTrigger','FinishQueue','Discard','ScryTop','ScryBottom','FinishScry','ArrangeLibrary'},
        select_action=select_action)
