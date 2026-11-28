"""Grade main-phase deployment and assignment of overlapping removal spells."""
from functools import lru_cache
import random
import re

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _setup_attack, apply_action, open_game, opening_decks, setup_choice
from .tactical_spells import _choose, _score, board, solve_spell
from .tactical_card_roles import LANDS, creature_names, named_card, mana_sources, role_cards
from .tactical_spell_roles import burn_amount, spell_candidates


FAMILIES = ('combat_development', 'answer_allocation')
@lru_cache(maxsize=1)
def team_bonuses():
    """Pair a static lord or a team-wide entry buff with eligible attackers."""
    pairs = []
    for c in role_cards('anthem'):
        if 'Creature' not in c.type_line or not 2 <= c.mana_value <= 5:
            continue
        rule = re.search(r'^(?:other (?:(\w+) )?creatures you control(?: with (flying))? get|when this creature enters, creatures you control get) \+\d+/\+\d+', c.oracle_text.lower(), re.M)
        if rule is None:
            continue
        tribe, ability = rule.groups()
        attackers = [n for n in creature_names(min_power=1, max_cost=3, exclude=('defender',))
                     if (not tribe or tribe in named_card(n).type_line.lower().split())
                     and (not ability or ability in named_card(n).combat_keywords)]
        if attackers:
            pairs.append((c.name, tuple(attackers)))
    return tuple(pairs)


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
        tactic = rng.choice(('haste', 'team_bonus', 'ordinary', 'ordinary'))
        if tactic == 'team_bonus':
            next_body, recipients = rng.choice(team_bonuses())
            first = rng.choice(recipients)
        else:
            bodies = creature_names(min_cost=2, max_cost=4, min_power=1,
                                    require=('haste',) if tactic == 'haste' else (),
                                    exclude=('defender',) if tactic == 'haste' else ('defender', 'haste'))
            next_body = rng.choice(bodies)
            first = rng.choice([n for n in creature_names(min_power=1, max_cost=3, exclude=('defender',))
                                if n != next_body])
        budget = named_card(next_body).mana_value
        tricks = [c for c in spell_candidates('pump') if c.mana_value <= budget]
        trick = rng.choice(tricks)
        held = [next_body, trick.name]
        deployed[seat] = [first]
        if rng.randrange(4):
            deployed[1-seat] = [rng.choice(creature_names(min_power=1, max_cost=5))]
        # The root needs to fund either hand card. Charge incidental colors for
        # the existing attacker before prioritizing the held cards' mana.
        lands[seat] = mana_sources(held + [first], fallback=rng.choice(LANDS))
        lands[1-seat] = mana_sources(deployed[1-seat], fallback=rng.choice(LANDS))
        attack_names = set()
    else:
        burn = rng.choice(spell_candidates('burn_any'))
        broad = rng.choice(spell_candidates('destroy') + spell_candidates('exile'))
        damage = burn_amount(burn)
        excluded = ('defender', 'hexproof', 'ward', 'indestructible')
        small = rng.choice(creature_names(min_power=1, max_toughness=damage, max_cost=5, exclude=excluded))
        large = rng.choice(creature_names(min_power=2, min_toughness=damage+1, max_cost=6, exclude=excluded))
        deployed[1-seat] = [small, large]
        held = [burn.name, broad.name]
        lands[seat] = mana_sources(held, fallback='Mountain')
        lands[1-seat] = mana_sources(deployed[1-seat], fallback=rng.choice(LANDS))
        attack_names = set(rng.choice(((small,), (large,), (small, large))))
        budget = None
    hands = [list(cs) for cs in deployed]
    hands[seat].extend(held)
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [],
                  dict(family=family, roles=hands, held=held))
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
                    move = _setup_attack(raw, menu, floor)
            elif raw['decision'] == 'discard':
                move = next((a for a in menu if a['kind'] == 'Discard' and objs[a['card']]['name'] in BASIC_LANDS), None)
            move = move or _choose(menu, 'Pass', 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers')
            move = move or setup_choice(raw)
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
            if any(o['name'] not in permanent_stats for side in ('P0','P1') for o in board(view, side)):
                raise SetupRejected('Additional creature outside the starting printed-stat objective')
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
                # Historical freeform records also contain Lightning Bolt.
                return 'use_burn' if name in {c.name for c in spell_candidates('burn_any')} or name == 'Lightning Bolt' else 'use_flexible_answer'
            return 'develop' if name in permanent_stats else 'pump'
        result['categories'] = sorted({category(a) for a in result['accepted_actions']})
    return result
