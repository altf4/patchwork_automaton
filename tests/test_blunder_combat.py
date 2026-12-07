import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.blunder_combat import CombatBlunders
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native Direct runtime')
@pytest.mark.parametrize('scenario', ['no_block', 'block_survives', 'attack_dies', 'stay_back', 'bad_block', 'good_block'])
def test_native_combat_forks_preserve_live_state(scenario):
    lethal = scenario in ('no_block', 'block_survives')
    replaceable_block = scenario in ('bad_block', 'good_block')
    hands = [['Bear Cub'], ['Savannah Lions' if lethal else 'Magnigoth Sentry']]
    lands = [['Forest'], ['Plains'] if lethal else ['Forest']]
    if replaceable_block:
        hands[1] = ['Llanowar Elves', 'Aegis Turtle']
        lands[1] = ['Island', 'Forest']
    setup = Setup(4, 'P0', opening_decks(RUNTIME, 4, 'P0', hands, lands), [], {})
    saw_combat = False
    tracker = CombatBlunders()
    events = []
    with open_game(RUNTIME, setup) as (game, raw):
        for seq in range(950):
            objects = {o['id']: o for o in raw['objects']}
            field = [o for o in objects.values() if o['zone'] == 'Battlefield']
            actor = raw['actor']
            player = raw['players'][1]
            mana = sum(o['controller'] == actor and bool(o['kinds'] & 2) and not o['tapped'] for o in field)

            def option(kind):
                return next((a for a in raw['actions'] if a['kind'] == kind), None)

            if raw.get('outcome'):
                events += tracker.advance(raw, seq=seq, source='endpoint', actions=[])
                break
            move = None
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'priority' and raw['step'] == 'Main1':
                move = option('PlayLand')
                if move is None:
                    capacity = 2 if actor == 'P0' else (1 if lethal or replaceable_block else 4)
                    if mana >= capacity:
                        move = option('AnnounceCast')
            elif raw['decision'] == 'attackers' and actor == 'P0' and not raw['attack_declarations']:
                expected = 3 if replaceable_block else 2
                if sum(bool(o['kinds'] & 1) for o in field) == expected and scenario != 'stay_back':
                    move = option('Attack')
            elif raw['decision'] == 'blockers' and actor == 'P1':
                if scenario == 'attack_dies' or (scenario == 'block_survives' and player['life'] == 2):
                    move = option('Block')
                if replaceable_block:
                    name = 'Llanowar Elves' if scenario == 'bad_block' else 'Aegis Turtle'
                    move = next((a for a in raw['actions'] if a['kind'] == 'Block'
                                 and objects[a['blocker']]['name'] == name), None)
                saw_combat = True
            for kind in ('Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass'):
                move = move or option(kind)
            move = move or setup_choice(raw)
            assert move is not None, raw['decision']
            source = 'automatic' if move == AUTO_PAY else 'policy'
            tracker.prepare(raw, source=source, actions=[move], seq=seq, native_game=game)
            assert game.observe(actor)['revision'] == raw['revision']
            events += tracker.advance(raw, source=source, actions=[move], seq=seq)
            if events or (scenario in ('block_survives', 'stay_back', 'good_block') and raw['turn'] > 26):
                break
            raw = apply_action(game, raw, move)
    if scenario == 'no_block':
        event, = events
        assert event['kind'] == 'fail_to_block_lethal'
        assert event['seat'] == 'P1' and event['alternative_life'] == 2
        assert [a['kind'] for a in event['alternative']] == ['Block', 'FinishBlockers']
    elif scenario == 'attack_dies':
        event, = events
        assert event['kind'] == 'throw_away_creature'
        assert event['seat'] == 'P0' and event['card'] == 'Bear Cub'
        assert event['alternative'] == [{'kind': 'FinishAttackers'}]
    elif scenario == 'bad_block':
        event, = events
        assert event['kind'] == 'throw_away_creature'
        assert event['seat'] == 'P1' and event['card'] == 'Llanowar Elves'
        assert [a['kind'] for a in event['alternative']] == ['Block', 'FinishBlockers']
    else:
        assert not events
    if scenario != 'stay_back':
        assert saw_combat
