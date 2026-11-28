"""Protect creatures from a pending removal spell using a generated native position."""
import random

from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks
from .tactical_spells import _choose, _target_card, board, solve_spell


# Some protectors also modify toughness. RustMage determines whether that
# matters against damage, independently of the hexproof/indestructible keyword.
_PROTECTION = {
    'Plains': ('Adamant Will', 'Take Up the Shield'),
    'Forest': ('Snakeskin Veil', 'Blossoming Defense'),
    'Island': ('Dive Down', 'Shore Up'),
}
_THREATS = {
    'targeted_exile': ('Plains', ('Swords to Plowshares', 'Angelic Edict')),
    'destroy_all': ('Plains', ('Day of Judgment', 'Fumigate')),
    'damage_all': ('Mountain', ('Pyroclasm',)),
    'targeted_destroy': ('Swamp', ('Murder',)),
}
_BODIES = {
    'Plains': ('Savannah Lions', 'Leonin Skyhunter', 'Brightblade Stoat'),
    'Forest': ('Grizzly Bears', 'Bear Cub', 'Magnigoth Sentry'),
    'Island': ('Piranha Fly', 'Daring Thunder-Thief'),
}


def generate_protection(runtime, seed):
    rng = random.Random(seed)
    seat = rng.randrange(2)
    actor = f'P{seat}'
    other = f'P{1 - seat}'
    threat_type = rng.choice(tuple(_THREATS))
    threat_color, names = _THREATS[threat_type]
    threat = rng.choice(names)
    colors = rng.sample(list(_PROTECTION), k=rng.choice((1, 2)))
    protectors = [rng.choice(_PROTECTION[color]) for color in colors]
    bodies = [rng.choice(_BODIES[rng.choice(colors)]) for _ in range(rng.randint(1, 2))]
    hands = [[], []]
    hands[seat], hands[1 - seat] = bodies + protectors, [threat]
    lands = [[], []]
    lands[seat], lands[1 - seat] = colors, [threat_color]
    start = rng.choice((actor, other))
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [], dict(
        family='protection', threat=threat_type, roles=hands, board_size=len(bodies),
    ))
    window = rng.choice(('Main1', 'Main2'))
    threat_announced = False
    with open_game(runtime, setup) as (game, raw):
        for _ in range(800):
            if raw['outcome'] is not None:
                break
            choices, decision = raw['actions'], raw['decision']
            objects = {o['id']: o for o in raw['objects']}
            if (threat_announced and decision == 'priority' and raw['actor'] == actor and raw['stack']
                    and any(a['kind'] == 'AnnounceCast' and objects[a['card']]['name'] in protectors
                            for a in choices)):
                return setup
            if decision == 'pay_costs':
                move = AUTO_PAY
            elif decision == 'priority':
                # Distribute lands over protector colors while building the position.
                land_plays = [a for a in choices if a['kind'] == 'PlayLand']
                in_play = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield'
                           and o['controller'] == raw['actor'] and o['name'] in BASIC_LANDS]
                move = min(land_plays, key=lambda a: in_play.count(objects[a['card']]['name']), default=None)
                if move is None and raw['actor'] == actor:
                    move = next((a for a in choices if a['kind'] == 'AnnounceCast'
                                 and objects[a['card']]['name'] in bodies), None)
                ready = (len(board(raw, actor)) == len(bodies) and
                         sum(o['zone'] == 'Battlefield' and o['controller'] == actor and not o['tapped']
                             and o['name'] in BASIC_LANDS for o in objects.values()) >= 4)
                if (move is None and ready and raw['actor'] == other and raw['active'] == other
                        and raw['step'] == window and not raw['stack'] and not threat_announced):
                    move = next((a for a in choices if a['kind'] == 'AnnounceCast'
                                 and objects[a['card']]['name'] == threat), None)
                    threat_announced = move is not None
                move = move or _choose(choices, 'Pass')
            elif decision == 'targets' and threat_announced:
                friendly = {o['id'] for o in board(raw, actor)}
                opts = [a for a in choices if a['kind'] == 'ChooseTarget' and _target_card(a) in friendly]
                move = rng.choice(opts) if opts else _choose(choices, 'FinishTargets')
            elif decision == 'discard':
                move = next((a for a in choices if a['kind'] == 'Discard' and objects[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(choices, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers')
            if move is None:
                raise SetupRejected(f'Unsupported protection setup decision {decision}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected('Could not produce an affordable protection choice on the stack')


def solve_protection(game, raw, *, max_nodes=6000, select_action=None):
    actor = raw['actor']
    if not raw['stack'] or raw['decision'] != 'priority' or not board(raw, actor):
        return dict(status='ungraded', reason='missing_pending_threat', nodes=0)
    # Value surviving bodies at their original stats. Pumping a creature whose
    # survival is already certain cannot improve this exercise's material score.
    material = {o['id']: o['power'] + o['toughness'] for o in board(raw, actor)}

    def score(view, player):
        result = view.get('outcome')
        terminal = 0 if result in (None, 'Draw') else (1 if result['Winner'] == player else -1)
        survived = sum(material.get(o['id'], 0) for o in board(view, player))
        return terminal, survived, view['players'][int(player[-1])]['hand_count']

    return solve_spell(game, raw, max_nodes=max_nodes, select_action=select_action,
                       stop=lambda v: not v['stack'] and not v.get('resolving'),
                       score=score, objective='resolve the pending threat, maximize surviving initial creature material, then conserve cards')
