"""Procedural choice of X and simultaneous-trigger order in native RustMage."""
import random
import re

from .tactical_card_roles import LANDS, mana_sources, named_card
from .tactical_spell_roles import spell_bodies, spell_candidates
from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _setup_attack, apply_action, open_game, opening_decks, setup_choice
from .tactical_spells import _choose, _moves, board, solve_spell

FAMILIES = ('x', 'trigger_order')


def generate_stack_choice(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown stack choice {family}')
    rng = random.Random(seed)
    side = rng.randrange(2)
    other = 1 - side
    actor = f'P{side}'
    lands, hands = [[], []], [[], []]
    if family == 'x':
        strategy = rng.choice(spell_candidates('x_spell')).name
        hands[side] = [strategy, rng.choice(spell_bodies(max_cost=5, single_hit=True)).name]
        hands[other] = [c.name for c in rng.sample(spell_bodies(max_cost=5, single_hit=True), rng.randint(1, 2))]
        bodies = [list(cards) for cards in hands]
        bodies[side].remove(strategy)
    else:
        partners = spell_candidates('attack_partner')
        draw_trigger = rng.randrange(2) == 0
        strategy = rng.choice([c.name for c in partners
                               if ('draw a card' in c.oracle_text.lower()) == draw_trigger])
        scaler = rng.choice(spell_candidates('attack_scaler')).name
        hands[side] = [scaler, strategy]
        if rng.randrange(2):
            hands[side].append(rng.choice(spell_bodies(max_cost=4, single_hit=True)).name)
        hands[other] = [c.name for c in rng.sample(spell_bodies(max_cost=5), rng.randint(0, 1))]
        bodies = hands
    lands = [mana_sources(cards, fallback=rng.choice(LANDS)) for cards in hands]
    start = rng.choice(('P0', 'P1'))
    setup = Setup(seed, start, opening_decks(runtime, seed, start, hands, lands), [],
                  dict(family=family, roles=hands, interaction=strategy))
    target = None
    delayed_turns = 2 * rng.randrange(3)
    floor = rng.choice((1, 2, 3, 7, 13, 20))
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1100):
            if raw['outcome'] or raw['turn'] > 38:
                break
            opts, decision = raw['actions'], raw['decision']
            owner = int(raw['actor'][1])
            objects = {o['id']: o for o in raw['objects']}
            if (family == 'x' and decision == 'x' or family == 'trigger_order' and decision == 'order_triggers'
                    and _has_attack_triggers(raw, (scaler, strategy))):
                if owner == side:
                    return setup
                break
            if target is None and all(set(cards) <= {o['name'] for o in board(raw, f'P{i}')}
                                      for i, cards in enumerate(bodies)):
                target = raw['turn'] + 2 + int(raw['active'] != actor) + delayed_turns
            if decision == 'priority':
                plays = [a for a in opts if a['kind'] == 'PlayLand']
                prior = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield' and o['controller'] == raw['actor']]
                if family == 'trigger_order' and sum(n in BASIC_LANDS for n in prior) >= 6:
                    plays = []
                move = min(plays, key=lambda a: prior.count(objects[a['card']]['name']), default=None)
                if move is None:
                    move = next((a for a in opts if a['kind'] == 'AnnounceCast' and objects[a['card']]['name'] in bodies[owner]), None)
                if (move is None and family == 'x' and raw['turn'] == target and owner == side and raw['step'] == 'Main1'):
                    move = next((a for a in opts if a['kind'] == 'AnnounceCast' and objects[a['card']]['name'] == strategy), None)
                move = move or _choose(opts, 'Pass')
            elif decision == 'pay_costs':
                move = AUTO_PAY
            elif decision == 'spell_cost':
                move = _choose(opts, 'ChooseSpellCost')
            elif decision == 'attackers':
                if family == 'trigger_order' and raw['turn'] == target:
                    move = _choose(opts, 'Attack', 'FinishAttackers')
                else:
                    move = _setup_attack(raw, opts, floor) if family == 'x' and owner == side else None
                    move = move or _choose(opts, 'FinishAttackers')
            elif decision == 'discard':
                move = next((a for a in opts if a['kind'] == 'Discard' and objects[a['card']]['name'] in BASIC_LANDS), None)
            else:
                move = _choose(opts, 'Keep', 'FinishOpeningHand', 'FinishBlockers')
            if move is None:
                move = setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported setup decision {decision} for {family}')
            raw = apply_action(game, raw, move)
            setup.actions.append(move)
    raise SetupRejected(f'Could not reach the {family} decision')


def _has_attack_triggers(raw, roles):
    sources = {packet['source']['card'] for packet in raw.get('waiting_triggers', ())}
    return raw['step'] == 'Attackers' and set(roles) <= sources


def _x(game, raw, max_nodes, select_action):
    choice = raw.get('x_choice') or {}
    full = {'minimum': 0, 'maximum': 2**32 - 1}
    if choice.get('intervals') != [full]:
        return dict(status='ungraded', reason='unexpected_x_domain', nodes=0)
    seat = int(raw['actor'][1])
    objects = {o['id']: o for o in raw['objects']}
    spell = objects[choice['card']['card']]['name']
    candidates = {card.name: card for card in spell_candidates('x_spell')}
    if spell not in candidates:
        return dict(status='ungraded', reason='unsupported_x_cost', nodes=0)
    cost = candidates[spell].mana_cost
    # The printed cost is the only cost in this subgame. A single basic pays
    # one mana; each occurrence of X consumes that amount again. Check the
    # colored requirements separately from total available sources.
    sources = [o['name'] for o in objects.values() if o['zone'] == 'Battlefield'
               and o['controller'] == raw['actor'] and o['name'] in BASIC_LANDS and not o['tapped']]
    pips = dict(zip('WUBRG', LANDS))
    if (any(raw['players'][seat]['mana']) or
            any(sources.count(land) < cost.count('{' + pip + '}') for pip, land in pips.items())):
        return dict(status='ungraded', reason='x_funding_or_search_bound', nodes=0)
    maximum = (len(sources) - candidates[spell].mana_value) // cost.count('{X}')
    if not 1 <= maximum <= 24:
        return dict(status='ungraded', reason='x_funding_or_search_bound', nodes=0)
    feasible = [dict(kind='ChooseX', value=x) for x in range(maximum + 1)]
    chosen = None
    if select_action is not None:
        chosen = select_action(raw, None)  # Full production decimal-factor domain.
        value = chosen.get('value')
        if chosen.get('kind') != 'ChooseX' or type(value) is not int or not 0 <= value <= full['maximum']:
            raise ValueError('Policy returned an action outside the native X domain')
        if value > maximum:
            return dict(status='sampled', score=[-2, 0, 0, 0], witness=[chosen], native_outcome=None,
                        nodes=1, failure='unfundable_X')
    def moves(view, extra):
        if view['decision'] == 'x':
            return feasible
        return _moves(view, extra)

    def score(view, actor):
        terminal = view.get('outcome')
        if terminal is not None:
            result = 0 if terminal == 'Draw' else (1 if terminal['Winner'] == actor else -1)
            return result, 0, 0, 0
        i = int(actor[1])
        available = sum(o['zone'] == 'Battlefield' and o['controller'] == actor and o['name'] in BASIC_LANDS
                        and not o['tapped'] for o in view['objects']) + sum(view['players'][i]['mana'])
        opposing = sum(o['power'] + o['toughness'] for o in board(view, f'P{1 - i}'))
        return 0, -opposing, view['players'][i]['life'] - view['players'][1 - i]['life'], available

    def select(view, actions):
        return chosen if view['decision'] == 'x' else select_action(view, actions)

    result = solve_spell(game, raw, max_nodes=max_nodes, stop=lambda v: v['decision'] == 'priority' and not v['stack'],
                         score=score, moves_fn=moves, select_action=select if chosen is not None else None,
                         objective='resolve the spell, maximize enemy creature material removed and life differential, then preserve mana')
    if result['status'] == 'verified':
        result['x_domain'] = full
        result['unfundable_range'] = {'minimum': maximum + 1, 'maximum': full['maximum']}
        result['categories'] = sorted({'zero' if a['value'] == 0 else 'all_available' if a['value'] == maximum
                                       else 'interior' for a in result['accepted_actions']})
        if not result['labels'] or result['labels'][0]['prefix']:
            # Every affordable amount could tie. The rest of the native
            # domain still fails the cost of this spell.
            result['labels'].insert(0, dict(prefix=[], actor=raw['actor'], decision='x',
                                    graded_actions=feasible, accepted_actions=result['accepted_actions']))
        root_label = result['labels'][0]
        root_label.update(x_domain=full, unfundable_range=result['unfundable_range'])
    return result


def solve_stack_choice(family, game, raw, *, max_nodes=6000, select_action=None):
    if family == 'x':
        return _x(game, raw, max_nodes, select_action)
    if family != 'trigger_order' or raw['decision'] != 'order_triggers':
        raise ValueError('Expected a supported stack-choice family and decision')
    initial = len(raw.get('waiting_triggers') or ())
    if initial < 2:
        return dict(status='ungraded', reason='missing_simultaneous_triggers', nodes=0)

    def settled(view):
        return view['decision'] == 'priority' and not view['stack'] and not view.get('waiting_triggers')

    def score(view, actor):
        return (view['players'][int(actor[1])]['hand_count'],
                sum(o['power'] for o in board(view, actor) if o['attacking']))

    def moves(view, extra):
        result = _moves(view, extra)
        if view['decision'] == 'priority':
            # Native ability proposals may include an activation beyond the
            # available mana. The only filtered pattern is an explicit, single
            # generic power-up with a turn-of-entry discount. These roles
            # entered on prior turns and this is the attack step.
            available = sum(view['players'][int(view['actor'][1])]['mana']) + sum(
                o['name'] in BASIC_LANDS and not o['tapped'] and o['controller'] == view['actor']
                for o in view['objects'] if o['zone'] == 'Battlefield')
            unfunded = set()
            activated_sources = {a['card'] for a in result if a['kind'] == 'AnnounceActivate'}
            for o in board(view, view['actor']):
                if o['id'] not in activated_sources or o.get('token'):
                    continue
                text = named_card(o['name']).oracle_text
                cost = re.search(r'Power-up — \{(\d+)\}:', text)
                if cost and text.count(':') == 1 and not o['summoning_sick'] and int(cost[1]) > available:
                    unfunded.add(o['id'])
            result = [a for a in result if not (a['kind'] == 'AnnounceActivate' and a.get('card') in unfunded)]
        return result

    result = solve_spell(game, raw, max_nodes=max_nodes, stop=settled, score=score, select_action=select_action,
                         extra_action_kinds={'PutTrigger'}, moves_fn=moves,
                         objective='resolve pending attack triggers, maximize cards drawn and total attacking power')
    if result['status'] == 'verified':
        scalers = {card.name for card in spell_candidates('attack_scaler')}
        packets = {packet['id']: packet['source']['card'] for packet in raw['waiting_triggers']}
        result['categories'] = sorted({'place_scaled_buff_first' if packets[a['id']] in scalers
                                       else 'place_other_trigger_first' for a in result['accepted_actions']})
    return result
