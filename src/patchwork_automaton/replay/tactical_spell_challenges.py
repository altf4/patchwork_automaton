"""Reach paired spell prompts by changing one point of prior combat damage."""
import random

from .tactical_card_roles import LANDS, mana_sources
from .tactical_spell_roles import burn_amount, pump_amount, spell_bodies, spell_candidates
from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, setup_choice
from .tactical_spells import _choose, _target_card, board


FAMILIES = ('stack', 'removal', 'timing')

def generate_spell_challenge(runtime, seed, family, variant):
    if family not in FAMILIES or variant not in ('base', 'pressure'):
        raise ValueError('Expected stack, removal or timing with a base or pressure variant')
    rng = random.Random(seed)
    attacking = rng.randrange(2)
    defending = 1 - attacking
    offense, defense = f'P{attacking}', f'P{defending}'
    start = rng.choice((offense, defense))
    bodies, spells = [[], []], [[], []]
    if family in ('stack', 'timing'):
        pump = rng.choice([c for c in spell_candidates('pump') if 'lifelink' not in c.oracle_text.lower()])
        spells[attacking].append(pump.name)
        increase = pump_amount(pump)
    if family == 'stack':
        burn = rng.choice(spell_candidates('burn_any'))
        spells[defending].append(burn.name)
        burn_damage = burn_amount(burn)
    if family == 'removal':
        spells[defending].append(rng.choice(spell_candidates('compensated_removal')).name)
    candidates = spell_bodies(single_hit=True, max_cost=5, max_toughness=burn_damage if family == 'stack' else 8)
    threat = rng.choice(candidates).name
    bodies[attacking].append(threat)
    pressure_source = defending if family == 'stack' else attacking
    # Identical native declaration counts preserve stack/attempt IDs. Last
    # attackers inflict one or two points to cross a lethal boundary.
    hitters = []
    for power in (1, 2):
        choices = [c.name for c in spell_bodies(min_power=power, max_power=power,
                                                 max_cost=5, single_hit=True)]
        field = [name for name in bodies[pressure_source] if name in choices]
        name = field[0] if field else rng.choice(choices)
        if not field:
            bodies[pressure_source].append(name)
        hitters.append(name)
    if rng.randrange(2):
        side = rng.randrange(2)
        bodies[side].append(rng.choice([c.name for c in candidates if c.name not in bodies[side]]))
    hands = [b + s for b, s in zip(bodies, spells)]
    colors = [mana_sources(cards, fallback=rng.choice(LANDS)) for cards in hands]
    engine_seed = rng.getrandbits(64)
    setup = Setup(engine_seed, start, opening_decks(runtime, engine_seed, start, hands, colors, size=40), [],
                  dict(family=family, roles=hands, offense=offense, variant=variant))
    # Prevent the name "pressure" from predicting the answer.
    extra_point = int((variant == 'pressure') == rng.choice((True, False)))
    quiet_rounds = rng.choice((2, 3, 4))
    ready_turn = None
    terminal_turn = None
    floor = None
    damaged = 1 - pressure_source
    with open_game(runtime, setup) as (game, raw):
        for _ in range(2200):
            if raw['outcome'] is not None or raw['turn'] > 59:
                break
            opts = raw['actions']
            decision, step, mover, turn = raw['decision'], raw['step'], raw['actor'], raw['turn']
            objs = {o['id']: o for o in raw['objects']}
            all_deployed = all(len(board(raw, f'P{i}')) == len(cards) for i, cards in enumerate(bodies))
            if ready_turn is None and all_deployed:
                ready_turn = turn
                power = next(o['power'] for o in board(raw, offense) if o['name'] == threat)
                if family == 'stack':
                    threshold = burn_damage
                elif family == 'removal':
                    threshold = power
                else:
                    threshold = power + increase
                floor = threshold + extra_point
                # Equal turn counts, hand sizes, deployed mana, and earlier
                # damage flags in both games. Only the last point may differ.
                terminal_turn = turn + 2 * (11 + quiet_rounds) + int(raw['active'] != offense)
            due = turn == terminal_turn
            if terminal_turn is not None and turn > terminal_turn:
                break
            if due and step == 'Blockers' and raw['players'][damaged]['life'] == floor:
                seat = attacking if family == 'timing' else defending
                if family == 'stack':
                    reached = mover == defense and decision == 'targets' and bool(raw['stack'])
                else:
                    reached = (mover == f'P{seat}' and decision == 'priority' and not raw['stack']
                               and _choose(opts, 'AnnounceCast'))
                if reached:
                    setup.tags.update(window=step, life=[p['life'] for p in raw['players']])
                    return setup
            if decision == 'pay_costs':
                move = AUTO_PAY
            elif decision == 'priority':
                lands = [a for a in opts if a['kind'] == 'PlayLand']
                sources = [o['name'] for o in objs.values() if o['controller'] == mover and o['zone'] == 'Battlefield']
                move = min(lands, key=lambda a: sources.count(objs[a['card']]['name']), default=None)
                casts = [a for a in opts if a['kind'] == 'AnnounceCast']
                if move is None:
                    move = next((a for a in casts if objs[a['card']]['name'] in bodies[int(mover[1])]), None)
                if (move is None and due and family == 'stack' and step == 'Blockers'
                        and ((mover == offense and not raw['stack']) or (mover == defense and raw['stack']))):
                    move = next((a for a in casts if objs[a['card']]['name'] in spells[int(mover[1])]), None)
                move = move or _choose(opts, 'Pass')
            elif decision == 'attackers':
                attacks = [a for a in opts if a['kind'] == 'Attack']
                move = None
                if due:
                    move = next((a for a in attacks if objs[a['card']]['name'] == threat), None)
                elif ready_turn is not None and mover == f'P{pressure_source}':
                    # Both histories first stop two points above the same
                    # threshold. Then one hit for one or two produces the pair.
                    last_hit = terminal_turn - 2 * quiet_rounds - int(family == 'stack')
                    if turn > ready_turn + 2 and turn < last_hit:
                        capacity = raw['players'][damaged]['life'] - (threshold + 2)
                        capacity -= sum(objs[e['card']]['power'] for e in raw['attack_declarations'])
                        move = next((a for a in attacks if objs[a['card']]['power'] <= capacity), None)
                    elif turn == last_hit and not raw['attack_declarations']:
                        hitter = hitters[0] if extra_point else hitters[1]
                        move = next((a for a in attacks if objs[a['card']]['name'] == hitter), None)
                move = move or _choose(opts, 'FinishAttackers')
            elif decision == 'targets':
                move = next((a for a in opts if _target_card(a) in
                             {o['id'] for o in board(raw, offense) if o['name'] == threat}), None)
            elif decision == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard' and objs[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishBlockers')
            if move is None:
                move = setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported {family} challenge preparation prompt {decision}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected(f'Could not reach {family} prompt at the requested life threshold')
