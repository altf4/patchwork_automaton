"""Native target, mode and sacrifice choices, graded through stack resolution."""
from functools import lru_cache
import random
import re

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _setup_attack, apply_action, open_game, opening_decks, setup_choice
from .tactical_card_roles import LANDS, choose_card, creature_names, mana_sources, named_card, role_cards
from .tactical_standard_pool import standard_combat_pool
from .tactical_spells import legacy_menu, _choose, _moves, _target_card, board, solve_spell


FAMILIES = ('anthem', 'sacrifice', 'modes', 'second_spell')
@lru_cache(maxsize=None)
def _role_names(role):
    return frozenset(c.name for c in role_cards(role))


def _bodies(rng, lands, count, *, max_cost=5):
    pool = sorted({name for land in lands for name in creature_names(land, max_cost=max_cost)})
    return rng.sample(pool, count)


@lru_cache(maxsize=None)
def _choices(role):
    if role == 'modal':
        return tuple(c for c in role_cards(role) if c.mana_value <= 5 and 'Choose one' in c.oracle_text
                     and re.search(r'• [^\n]*(?:target creature|target artifact|target enchantment)', c.oracle_text.lower()))
    if role == 'sacrifice':
        return tuple(c for c in role_cards('self_sacrifice') if c.mana_value <= 5 and any(
            'sacrifice' in line and ':' in line and 'only as a sorcery' not in line
            and re.search(r'draw|deal|gain|put a|create|return', line.split(':', 1)[-1])
            for line in c.oracle_text.lower().splitlines()))
    if role == 'end_step_trick':
        return tuple(c for c in role_cards('trick') if c.mana_value <= 3 and 'until end of turn' in c.oracle_text
                     and 'target creature' in c.oracle_text.lower() and 'choose ' not in c.oracle_text.lower())
    if role == 'payoff':
        return tuple(c for c in role_cards('second_spell') if 'Creature' in c.type_line and c.mana_value <= 6)
    raise ValueError(role)


def generate_exchange(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown tactical exchange {family}')
    if family == 'second_spell':
        return _second_spell(runtime, seed)
    rng = random.Random(seed)
    side = rng.randrange(2)
    other = 1 - side
    responder = f'P{side}'
    permanents = [[], []]
    lands = [[], []]
    if family == 'sacrifice':
        outlet = rng.choice(_choices('sacrifice'))
        color = rng.choice(outlet.lands or LANDS)
        permanents[side] = [outlet.name, *_bodies(rng, (color,), 1)]
        removal = choose_card(rng, 'removal', max_cost=5)
        defense_color = rng.choice(removal.lands or LANDS)
        permanents[other] = _bodies(rng, (defense_color,), rng.randint(0, 2))
        spell = removal.name
        target_name = rng.choice(permanents[side])
        caster = other
    else:
        caster = side
        anthem = choose_card(rng, 'anthem', max_cost=6)
        color = rng.choice(anthem.lands or LANDS)
        if family == 'anthem':
            permanents[other] = [anthem.name, *_bodies(rng, (color,), rng.randint(1, 3))]
            # Match the removal's legal type to the permanent that boosts the team.
            legal_types = [kind.lower() for kind in ('Creature', 'Enchantment', 'Artifact') if kind in anthem.type_line]
            removals = [c for c in role_cards('removal') if c.mana_value <= 6 and (
                'nonland permanent' in c.oracle_text.lower() or
                any(kind in c.oracle_text.lower() for kind in legal_types))]
            spell = rng.choice(removals).name
        else:
            spell = rng.choice(_choices('modal')).name
            # Offer both a creature and another permanent the spell can affect.
            permanents[other] = [anthem.name, *_bodies(rng, (color,), rng.randint(1, 2))]
            if 'target artifact' in named_card(spell).oracle_text.lower():
                artifacts = [c for c in standard_combat_pool() if c.passive and 'Artifact' in c.type_line
                             and c.mana_value <= 5]
                permanents[other].append(rng.choice(artifacts).name)
            elif 'flying' in named_card(spell).oracle_text.lower():
                permanents[other].append(rng.choice(creature_names(max_cost=4, require=('flying',))))
    # All colors come from the cards chosen for their tactical roles.
    hands = [list(cards) for cards in permanents]
    hands[caster].append(spell)
    lands = [mana_sources(hand, fallback=rng.choice(LANDS)) for hand in hands]
    start = rng.choice(('P0', 'P1'))
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [],
                  dict(family=family, roles=hands, spell=spell))
    if family == 'sacrifice':
        setup.tags['outlet'] = outlet.name
    elif family == 'anthem':
        setup.tags['team_bonus'] = anthem.name
    window = rng.choice(('Main1', 'Main2'))
    announced = False
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1600):
            if raw.get('outcome') or raw['turn'] > 40:
                break
            opts = raw['actions']
            actor = int(raw['actor'][-1])
            decision = raw['decision']
            objects = {o['id']: o for o in raw['objects']}
            if announced:
                if family == 'anthem' and decision == 'targets':
                    targets = {objects[card]['name'] for a in opts if (card := _target_card(a)) in objects}
                    if anthem.name not in targets or not (targets - {anthem.name}):
                        raise SetupRejected('Boosting permanent and alternative must both be legal targets')
                    return setup
                if family == 'modes' and any('Mode' in a['kind'] for a in opts):
                    return setup
                if (family == 'sacrifice' and raw['actor'] == responder and decision == 'priority' and raw['stack']
                        and any(a['kind'] == 'AnnounceActivate' for a in opts)):
                    return setup
            if decision == 'pay_costs':
                move = AUTO_PAY
            elif decision == 'priority':
                spells = [a for a in opts if a['kind'] == 'AnnounceCast']
                plays = [a for a in opts if a['kind'] == 'PlayLand']
                prior = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield' and o['controller'] == raw['actor']]
                move = min(plays, key=lambda a: prior.count(objects[a['card']]['name']), default=None)
                if move is None:
                    move = next((a for a in spells if objects[a['card']]['name'] in permanents[actor]), None)
                ready = all(sum(o['zone'] == 'Battlefield' and o['controller'] == f'P{i}' and o['name'] in cards
                                for o in objects.values()) == len(cards) for i, cards in enumerate(permanents))
                if (move is None and ready and raw['turn'] >= 10 and actor == caster and raw['active'] == f'P{caster}'
                        and raw['step'] == window and not raw['stack'] and not announced):
                    move = next((a for a in spells if objects[a['card']]['name'] == spell), None)
                    announced = move is not None
                move = move or _choose(opts, 'Pass')
            elif decision == 'targets' and family == 'sacrifice' and announced:
                ids = {o['id'] for o in board(raw, responder) if o['name'] == target_name}
                move = next((a for a in opts if _target_card(a) in ids), None)
                if move is None:
                    raise SetupRejected('The removal cannot target the intended permanent')
            elif decision == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard' and objects[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass',
                               'FinishTargets', 'ChooseTarget', 'PutTrigger', 'FinishQueue', 'ScryTop', 'FinishScry')
            move = move or setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported {family} setup decision {decision}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
    raise SetupRejected(f'Could not reach the {family} decision')


def _second_spell(runtime, seed):
    rng = random.Random(seed)
    side = rng.randrange(2)
    other = 1 - side
    actor = f'P{side}'
    payoff = rng.choice(_choices('payoff')).name
    trick = rng.choice(_choices('end_step_trick'))
    colors = mana_sources([payoff, trick.name], fallback=rng.choice(LANDS))
    payoffs = [payoff]
    alternatives = [c.name for c in _choices('payoff') if c.name != payoff and set(c.lands) <= set(colors)]
    if alternatives and rng.randrange(5) == 0:
        payoffs.append(rng.choice(alternatives))
    tricks = [trick.name]
    extras = [c.name for c in _choices('end_step_trick') if c.name != trick.name and set(c.lands) <= set(colors)]
    if extras and rng.randrange(4) == 0:
        tricks.append(rng.choice(extras))
    prior_casts = rng.choice((0, 0, 1, 1, 1, 2))
    bodies = _bodies(rng, colors, max(prior_casts, rng.choice((1, 1, 2, 3))), max_cost=3)
    early, later = bodies[:len(bodies) - prior_casts], bodies[len(bodies) - prior_casts:]
    enemy_land = rng.choice(LANDS)
    enemies = _bodies(rng, (enemy_land,), rng.choice((0, 1, 1, 2)), max_cost=4)
    hands, lands = [[], []], [[], []]
    hands[side], lands[side] = [*payoffs, *bodies, *tricks], colors
    hands[other], lands[other] = enemies, [enemy_land]
    start = rng.choice(('P0', 'P1'))
    target_turn = 2 * rng.randint(8, 11) - 1 + int(start != actor)
    engine_seed = rng.getrandbits(64)
    setup = Setup(engine_seed, start, opening_decks(runtime, engine_seed, start, hands, lands), [],
                  dict(family='second_spell', roles=hands, payoff=payoff))
    floors = [rng.choice((1, 2, 5, 12, 20)) for _ in range(2)]
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1200):
            if raw.get('outcome') or raw['turn'] > target_turn:
                break
            opts = raw['actions']
            seat = int(raw['actor'][1])
            objects = {o['id']: o for o in raw['objects']}
            if (raw['turn'] == target_turn and raw['actor'] == actor and raw['step'] == 'End'
                    and raw['decision'] == 'priority' and not raw['stack']):
                if (raw['players'][side]['spells_cast_this_turn'] == prior_casts
                        and {o['name'] for o in board(raw, actor)} == set(payoffs + bodies)
                        and {o['name'] for o in board(raw, f'P{other}')} == set(enemies)
                        and any(a['kind'] == 'AnnounceCast' for a in opts)):
                    return setup
                break
            move = None
            if raw['decision'] == 'priority':
                plays = [a for a in opts if a['kind'] == 'PlayLand']
                sources = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield'
                           and o['controller'] == raw['actor'] and o['name'] in BASIC_LANDS]
                move = min(plays, key=lambda a: sources.count(objects[a['card']]['name']), default=None)
                wanted = enemies if seat == other else payoffs + early + (later if raw['turn'] == target_turn else [])
                if move is None:
                    move = next((a for a in opts if a['kind'] == 'AnnounceCast'
                                 and objects[a['card']]['name'] in wanted), None)
                move = move or _choose(opts, 'Pass')
            elif raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'attackers' and raw['turn'] < target_turn:
                # Unblocked attacks establish real life totals, including cases
                # where a second-spell damage trigger ends the game.
                attackers = [a for a in opts if a['kind'] == 'Attack'
                             and objects[a['card']]['name'] in bodies + enemies]
                move = _setup_attack(raw, attackers, floors[1 - seat], avoid_lifelink=True)
            elif raw['decision'] == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard' and objects[a['card']]['name'] in BASIC_LANDS), None)
            elif raw['decision'] == 'targets':
                own = {o['id'] for o in board(raw, raw['actor'])}
                move = next((a for a in opts if _target_card(a) in own), None)
            move = move or _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers',
                                   'FinishTargets', 'ChooseTarget', 'PutTrigger', 'ChooseTrigger', 'OrderTrigger', 'FinishQueue')
            move = move or setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported second-spell setup stage {raw["decision"]}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected('Could not reach a second-spell payoff choice')


def solve_exchange(family, game, raw, *, max_nodes=6000, select_action=None):
    if family not in FAMILIES:
        raise ValueError(f'Unknown tactical exchange {family}')

    def score(view, player):
        i = int(player[-1])
        outcome = view['outcome']
        if outcome is not None:
            return (0 if outcome == 'Draw' else 1 if outcome['Winner'] == player else -1, 0, 0, 0)
        creatures = sum((o['power'] + o['toughness']) * (1 if o['controller'] == player else -1)
                        for o in view['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1)
        cards = view['players'][i]['hand_count'] - view['players'][1 - i]['hand_count']
        life = view['players'][i]['life'] - view['players'][1 - i]['life']
        if family == 'second_spell':
            return 0, creatures, life, cards
        return 0, creatures, cards, life

    def resolved(view):
        if family == 'second_spell':
            # The pump has expired. Only a real life change or a permanent
            # counter from the second-spell trigger can justify spending it.
            return view['turn'] > raw['turn']
        return view['decision'] == 'priority' and not view['stack'] and not view.get('resolving')

    def moves(view, extra):
        if legacy_menu() and family == 'sacrifice' and view['decision'] == 'priority':
            # Lackey creates a Treasure as its last effect. The only remaining
            # friendly hand cards are basics and the outlet is in the graveyard.
            # Floating mana cannot change the resolution of the pending removal.
            treasure = {o['id'] for o in view['objects'] if o['name'] == 'Treasure'}
            view = dict(view, actions=[a for a in view['actions'] if not
                        (a['kind'] == 'AnnounceMana' and a.get('card') in treasure)])
        return _moves(view, extra)

    extra = {'ChooseMode', 'FinishModes', 'SelectMode'}
    if family == 'second_spell':
        # Stacked payoffs may be ordered, and Bulk Up can be cast again from
        # the graveyard. Enumerate these legal strategic moves on every line.
        extra.update(('PutTrigger', 'FinishQueue', 'AnnounceFlashback'))
    result = solve_spell(game, raw, max_nodes=max_nodes, score=score, stop=resolved,
                         select_action=select_action, moves_fn=moves,
                         extra_action_kinds=extra,
                         objective=('resolve surviving creature material, life and hand differential after cleanup'
                                    if family == 'second_spell' else
                                    'resolve stack, maximize surviving creature stat differential, hand differential, then life differential'))
    if result['status'] == 'verified' and family == 'anthem':
        anthem_ids = {o['id'] for o in raw['objects'] if o['name'] in _role_names('anthem')}
        result['categories'] = sorted({'remove_anthem' if _target_card(a) in anthem_ids else 'remove_other'
                                       for a in result['accepted_actions']})
    elif result['status'] == 'verified' and family == 'modes':
        # Mode indices refer to real printed modes of this particular spell.
        result['categories'] = sorted({str(a.get('mode', a.get('index', a['kind']))) for a in result['accepted_actions']})
    return result
