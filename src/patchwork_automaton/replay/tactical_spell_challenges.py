"""Reach paired spell prompts by changing one point of prior combat damage."""
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks
from .tactical_spells import _choose, _target_card, board


FAMILIES = ('stack', 'removal', 'timing')

# These roles have no activated, triggered, lifelink, or double-strike ability.
# The stack exercise uses threats which all three damage spells can kill.
_SMALL = (
    ('Goblin Piker', 'Mountain'), ('Swab Goblin', 'Mountain'),
    ('Savannah Lions', 'Plains'), ('Leonin Skyhunter', 'Plains'),
    ('Grizzly Bears', 'Forest'), ('Bear Cub', 'Forest'),
)
_LARGE = (
    ('Hill Giant', 'Mountain'), ('Skyraker Giant', 'Mountain'),
    ('Magnigoth Sentry', 'Forest'), ('Colossadactyl', 'Forest'),
    ('Highborn Vampire', 'Swamp'), ('Daring Thunder-Thief', 'Island'),
)
_UNIT = (('Ankle Biter', 'Forest'), ('Squirrelanoids', 'Swamp'), ('Dragon Sniper', 'Forest'))
_TWO = tuple(role for role in _SMALL if role[0] != 'Leonin Skyhunter')
_PUMPS = (('Giant Growth', 'Forest', 3), ('Titanic Growth', 'Forest', 4),
          ('Sure Strike', 'Mountain', 3), ('Adamant Will', 'Plains', 2))
_BURN = (('Shock', 'Mountain', 2), ('Lightning Strike', 'Mountain', 3), ('Lightning Bolt', 'Mountain', 3))
_REMOVAL = ('Get Lost', 'Stroke of Midnight', 'Swords to Plowshares')


def generate_spell_challenge(runtime, seed, family, variant):
    if family not in FAMILIES or variant not in ('base', 'pressure'):
        raise ValueError('Expected stack, removal or timing with a base or pressure variant')
    rng = random.Random(seed)
    attacking = rng.randrange(2)
    defending = 1 - attacking
    offense, defense = f'P{attacking}', f'P{defending}'
    start = rng.choice((offense, defense))
    threat, color = rng.choice(_SMALL if family == 'stack' else _SMALL + _LARGE)
    bodies, spells, colors = [[], []], [[], []], [[], []]

    def add_body(side, role):
        name, color = role
        bodies[side].append(name)
        colors[side].append(color)

    add_body(attacking, (threat, color))
    pressure_source = defending if family == 'stack' else attacking
    one = rng.choice(_UNIT)
    add_body(pressure_source, one)
    # Both branches declare one grounded attacker on the last preparation
    # combat. Matching the number of native actions even preserves the IDs of
    # the in-progress cast and stack entries at the two target prompts.
    two = next((role for role in _TWO if role[0] in bodies[pressure_source]), None)
    if two is None:
        two = rng.choice(_TWO)
        add_body(pressure_source, two)
    if rng.randrange(2):
        side = rng.randrange(2)
        spare = [role for role in _SMALL + _LARGE if role[0] not in bodies[side]]
        add_body(side, rng.choice(spare))
    if family in ('timing', 'stack'):
        pump, color, increase = rng.choice(_PUMPS)
        spells[attacking].append(pump)
        colors[attacking].append(color)
    if family == 'stack':
        burn, color, burn_damage = rng.choice(_BURN)
        spells[defending].append(burn)
        colors[defending].append(color)
    elif family == 'removal':
        spells[defending].append(rng.choice(_REMOVAL))
        colors[defending].append('Plains')
    # An empty defending board needs only basic lands, in any color.
    for seat, palette in enumerate(colors):
        colors[seat] = list(dict.fromkeys(palette)) or [rng.choice(sorted(BASIC_LANDS))]
    hands = [a + b for a, b in zip(bodies, spells)]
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
                        hitter = one[0] if extra_point else two[0]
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
                raise SetupRejected(f'Unsupported {family} challenge preparation prompt {decision}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected(f'Could not reach {family} prompt at the requested life threshold')
