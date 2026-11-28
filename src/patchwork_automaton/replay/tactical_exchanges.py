"""Native target, mode and sacrifice choices, graded through stack resolution."""
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _CREATURES_BY_LAND, _setup_attack, apply_action, open_game, opening_decks
from .tactical_spells import _choose, _moves, _target_card, board, solve_spell


FAMILIES = ('anthem', 'sacrifice', 'modes', 'second_spell')
_ANTHEMS = {
    'Anthem of Champions': ('Forest', 'Plains'),
    "Warleader's Call": ('Plains', 'Mountain'),
    'Empyrean Eagle': ('Island', 'Plains'),
}
_SACRIFICE = {
    'Reckless Lackey': 'Mountain',
    'Fanatical Firebrand': 'Mountain',
    'Living Lectern': 'Island',
    'Illvoi Galeblade': 'Island',
}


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
        outlet = rng.choice(tuple(_SACRIFICE))
        color = _SACRIFICE[outlet]
        lands[side] = [color]
        permanents[side] = [outlet, rng.choice(_CREATURES_BY_LAND[color])]
        lands[other] = [rng.choice(('Swamp', 'Plains'))]
        permanents[other] = rng.sample(_CREATURES_BY_LAND[lands[other][0]], k=rng.randint(0, 2))
        spell = ('Murder' if lands[other] == ['Swamp'] else rng.choice(('Angelic Edict', 'Swords to Plowshares')))
        target_name = rng.choice(permanents[side])
        caster = other
    else:
        caster = side
        use_anthem = family == 'anthem' or rng.choice((True, False))
        if use_anthem:
            anthem = rng.choice(tuple(_ANTHEMS))
            lands[other] = list(_ANTHEMS[anthem])
            permanents[other].append(anthem)
            for _ in range(rng.randint(1, 3)):
                color = rng.choice(lands[other])
                permanents[other].append(rng.choice(_CREATURES_BY_LAND[color]))
            if family == 'modes':
                # This modal spell has both a flyer and an enchantment target.
                if anthem == 'Empyrean Eagle':
                    permanents[other].append('Anthem of Champions')
                    lands[other].append('Forest')
                elif not any(c in ("Healer's Hawk", 'Leonin Skyhunter') for c in permanents[other]):
                    permanents[other].append("Healer's Hawk")
                lands[side], spell = ['Forest'], 'Pawpatch Formation'
            else:
                lands[side] = ['Plains']
                spell = rng.choice(('Get Lost', 'Stroke of Midnight'))
        else:
            spell = 'Abrade'
            lands[side] = ['Mountain']
            color = rng.choice(tuple(_CREATURES_BY_LAND))
            lands[other] = [color]
            permanents[other] = [rng.choice(_CREATURES_BY_LAND[color]),
                                 rng.choice(('Gleaming Barrier', 'Walking Sarcophagus', 'Iron Giant'))]
    hands = [list(cards) for cards in permanents]
    hands[caster].append(spell)
    start = rng.choice(('P0', 'P1'))
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [],
                  dict(family=family, roles=hands, spell=spell))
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
                if family == 'anthem' and decision == 'targets' and len(opts) > 2:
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
            elif decision == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard' and objects[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass')
            if move is None:
                raise SetupRejected(f'Unsupported {family} setup decision {decision}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
    raise SetupRejected(f'Could not reach the {family} decision')


_SECOND_PAYOFFS = {
    'Devoted Duelist': ('Mountain',), 'Hearthborn Battler': ('Mountain',),
    'Cori Mountain Stalwart': ('Mountain', 'Plains'), 'Sunstar Lightsmith': ('Plains',),
    'Illvoi Operative': ('Island',), 'Razzle-Dazzler': ('Island',),
    'Wingblade Disciple': ('Island',),
}
_END_STEP_TRICKS = {
    'Mountain': ('Sure Strike', 'Bulk Up'),
    'Forest': ('Giant Growth', 'Titanic Growth', 'Blossoming Defense'),
    'Island': ('Jump', 'Shore Up', 'Dive Down'),
}


def _second_spell(runtime, seed):
    rng = random.Random(seed)
    side = rng.randrange(2)
    other = 1 - side
    actor = f'P{side}'
    payoff = rng.choice(tuple(_SECOND_PAYOFFS))
    trick_color = rng.choice(tuple(_END_STEP_TRICKS))
    colors = list(dict.fromkeys((*_SECOND_PAYOFFS[payoff], trick_color)))
    payoffs = [payoff]
    alternatives = [name for name, sources in _SECOND_PAYOFFS.items()
                    if name != payoff and set(sources) <= set(colors)]
    if alternatives and rng.randrange(5) == 0:
        payoffs.append(rng.choice(alternatives))
    tricks = rng.sample(_END_STEP_TRICKS[trick_color], k=1 + int(rng.randrange(4) == 0))
    prior_casts = rng.choice((0, 0, 1, 1, 1, 2))
    body_pool = [c for land in colors for c in _CREATURES_BY_LAND[land]]
    n_bodies = min(len(body_pool), max(prior_casts, rng.choice((1, 1, 2, 3))))
    bodies = rng.sample(body_pool, k=n_bodies)
    early, later = bodies[:n_bodies - prior_casts], bodies[n_bodies - prior_casts:]
    enemy_land = rng.choice(tuple(_CREATURES_BY_LAND))
    enemies = rng.sample(_CREATURES_BY_LAND[enemy_land], k=rng.choice((0, 1, 1, 2)))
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
        if family == 'sacrifice' and view['decision'] == 'priority':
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
        anthem_ids = {o['id'] for o in raw['objects'] if o['name'] in _ANTHEMS}
        result['categories'] = sorted({'remove_anthem' if _target_card(a) in anthem_ids else 'remove_other'
                                       for a in result['accepted_actions']})
    elif result['status'] == 'verified' and family == 'modes':
        # Mode indices refer to real printed modes of this particular spell.
        result['categories'] = sorted({str(a.get('mode', a.get('index', a['kind']))) for a in result['accepted_actions']})
    return result
