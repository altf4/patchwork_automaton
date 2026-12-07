import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.blunder_stack import StackBlunders
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


def _native_pair(case, mistake):
    if case == 'duplicate':
        focal, second = 'Murder', "Hero's Downfall"
        hands = ([focal, second], ['Bear Cub'])
        lands = ('Swamp', 'Forest')
    elif case == 'bounce':
        focal, second = 'Enter the Enigma', 'Unsummon'
        hands = ([focal, second, 'Bear Cub'], [])
        lands = (('Island', 'Forest'), 'Swamp')
    else:
        focal, second = 'Sugar Rush', 'Umbral Collar Zealot'
        hands = ([focal, second, 'Bear Cub'], [])
        lands = (('Swamp', 'Forest'), 'Island')
    seed = 43313363
    setup = Setup(seed, 'P0', opening_decks(RUNTIME, seed, 'P0', hands, lands), [], {})
    tracker = StackBlunders()
    cast = {}
    seen = set()
    events = []
    used_second = False
    with open_game(RUNTIME, setup) as (game, raw):
        for seq in range(900):
            opportunity = raw['actor'] == raw['active'] == 'P0' and raw['step'] == 'Main1'
            objects = {o['id']: o for o in raw['objects']}
            field = {o['name']: o['id'] for o in objects.values() if o['zone'] == 'Battlefield'}
            names = [row['source']['card'] for row in raw['stack']]
            if opportunity and not names and focal in cast and 'Bear Cub' not in field and (used_second or not mistake):
                events.extend(tracker.advance(raw, seq, 'endpoint', ()))
                return events, raw['players'][0]['cards_drawn_this_turn']
            menu = raw['actions']
            action = None
            if raw['decision'] == 'priority':
                if raw['actor'] == raw['active'] and not names:
                    action = next((a for a in menu if a['kind'] == 'PlayLand'), None)
                desired = []
                if not names and raw['actor'] == raw['active'] and raw['turn'] >= 4:
                    desired = ['Bear Cub'] + ([second] if case == 'sacrifice' else [])
                    if opportunity and raw['turn'] >= 13 and 'Bear Cub' in field and focal not in cast:
                        desired.append(focal)
                if opportunity and not used_second and (names == [focal] if mistake else not names and focal in cast):
                    if case == 'sacrifice':
                        action = next((a for a in menu if a['kind'] == 'AnnounceActivate'
                                       and a.get('card') == field.get(second)), None) or action
                    elif case == 'bounce' or mistake:
                        desired.append(second)
                action = action or next((a for a in menu if a['kind'] == 'AnnounceCast'
                                         and objects[a['card']]['name'] in desired
                                         and objects[a['card']]['name'] not in cast), None)
                action = action or next((a for a in menu if a['kind'] == 'Pass'), None)
            elif raw['decision'] == 'targets':
                action = next(a for a in menu if a['kind'] == 'ChooseTarget' and a['target'] == {'Card': field['Bear Cub']})
            elif raw['decision'] == 'pay_costs':
                action = AUTO_PAY
            elif raw['decision'] in ('effect_choice', 'additional_cost'):
                action = next((a for a in menu if a['kind'] in ('Sacrifice', 'ChooseAdditionalCost')
                               and a['object']['card'] == field.get('Bear Cub')), None)
            action = action or next((a for a in menu if a['kind'] in ('Keep', 'FinishOpeningHand', 'FinishAttackers',
                                                                     'FinishBlockers', 'Pass')), None)
            action = action or setup_choice(raw)
            assert action is not None, (case, seq, raw['decision'], raw['actions'])
            if action['kind'] == 'AnnounceCast':
                name = objects[action['card']]['name']
                cast[name] = dict(seat=raw['actor'], card=name, turn=raw['turn'], step=raw['step'], seq=seq)
                used_second |= name == second and case != 'sacrifice'
            elif action['kind'] in ('Sacrifice', 'ChooseAdditionalCost'):
                used_second = True
            events.extend(tracker.advance(raw, seq, 'policy' if action != AUTO_PAY else 'automatic', (action,)))
            for item in raw['stack']:
                name = item['source']['card']
                if item['id'] not in seen and item['kind'] == 'Spell' and name in cast:
                    tracker.commit(raw, item, cast[name], seq)
                seen.add(item['id'])
            raw = apply_action(game, raw, action)
    raise AssertionError((case, mistake, used_second, cast, names))


@pytest.mark.parametrize(('case', 'event'), [('duplicate', 'duplicate_removal'), ('bounce', 'fizzle_own_spell'),
                                            ('sacrifice', 'fizzle_own_spell')])
@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires schema-227 Direct runtime')
def test_only_the_bad_order_flags_in_rustmage(case, event):
    mistaken, mistaken_draws = _native_pair(case, True)
    legal, legal_draws = _native_pair(case, False)
    assert [(row['kind'], row['seat'], row['target_card']) for row in mistaken] == [(event, 'P0', 'Bear Cub')]
    assert not legal
    assert legal_draws - mistaken_draws == (0 if case == 'duplicate' else 1)
