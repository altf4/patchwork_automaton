import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.blunder_choices import ChoiceBlunders
from patchwork_automaton.replay.tactical_setup import (
    AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice,
)


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))
NATIVE = pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires schema-227 Direct runtime')


def _step(raw, overrides=()):
    moves = raw['actions']
    if raw['decision'] == 'pay_costs':
        return AUTO_PAY
    option = next((o for predicate in overrides for o in moves if predicate(o)), None)
    return (option or next((o for kind in ('PlayLand', 'Keep', 'FinishOpeningHand', 'FinishTargets',
                                          'FinishAttackers', 'FinishBlockers', 'Pass', 'Discard')
                            for o in moves if o['kind'] == kind), None)
            or setup_choice(raw))


def _target(player):
    return dict(kind='ChooseTarget', target={'Player': player})


@NATIVE
@pytest.mark.parametrize(('card', 'mana', 'benefit', 'field'), [
    ('Combat Tutorial', 'Island', 'draw', 'cards_drawn_this_turn'),
    ('Restorative Technique', 'Forest', 'life', 'life'),
])
def test_native_benefit_recipient_replays_both_choices(card, mana, benefit, field):
    seed = 53
    decks = opening_decks(RUNTIME, seed, 'P0', [[card], []], [mana, 'Forest'])
    with open_game(RUNTIME, Setup(seed, 'P0', decks, [], {})) as (game, raw):
        mulligans = 0
        for _ in range(180):
            if raw['decision'] == 'targets' and _target('P0') in raw['actions']:
                break
            options = [lambda a: a['kind'] == 'AnnounceCast'] if raw['turn'] >= 5 else []
            if raw['actor'] == 'P1' and raw['decision'] == 'mulligan' and mulligans < 2:
                options = [lambda a: a['kind'] == 'Mulligan']
            action = _step(raw, options)
            mulligans += action['kind'] == 'Mulligan'
            raw = apply_action(game, raw, action)
        assert raw['decision'] == 'targets'
        for seat in ('P0', 'P1'):
            with game.clone() as branch:
                observer = ChoiceBlunders()
                view = raw
                before = view['players'][int(seat[1])][field]
                event = None
                for seq in range(30):
                    action = _target(seat) if seq == 0 else _step(view)
                    event = observer.observe(view, source='policy', actions=[action], seq=seq)
                    if view['players'][int(seat[1])][field] == before + 2:
                        break
                    view = apply_action(branch, view, action)
                assert view['players'][int(seat[1])][field] == before + 2
                if seat == 'P1':
                    assert event['kind'] == 'benefit_opponent'
                    assert event['alternative'] == _target('P0')
                    assert event['benefit'] == dict(kind=benefit, amount=2)
                else:
                    assert event is None


@NATIVE
def test_native_tribute_keeps_either_gnome_and_scores_only_stronger_sacrifice():
    seed = 74
    decks = opening_decks(RUNTIME, seed, 'P0', [["Tinker's Tote", 'Snakeskin Veil'], ['Tribute to Hunger']],
                          [['Plains', 'Forest'], 'Swamp'])
    with open_game(RUNTIME, Setup(seed, 'P0', decks, [], {})) as (game, raw):
        for _ in range(220):
            if raw['decision'] == 'effect_choice' and any(a['kind'] == 'Sacrifice' for a in raw['actions']):
                break
            objects = {o['id']: o for o in raw['objects']}
            tokens = [o for o in raw['objects'] if o.get('token') and o['zone'] == 'Battlefield']
            allowed = {"Tinker's Tote": 7, 'Snakeskin Veil': 9, 'Tribute to Hunger': 10}
            options = [
                lambda a: (a['kind'] == 'AnnounceCast' and not raw['stack']
                           and raw['turn'] >= allowed.get(objects[a['card']]['name'], 99)),
                lambda a: (a['kind'] == 'ChooseTarget' and (a['target'] == {'Player': 'P0'}
                           or tokens and a['target'] == {'Card': tokens[0]['id']})),
            ]
            raw = apply_action(game, raw, _step(raw, options))
        sacrifices = [a for a in raw['actions'] if a['kind'] == 'Sacrifice']
        assert raw['decision'] == 'effect_choice' and len(sacrifices) == 2
        targets = {o['id']: o for o in raw['objects']}
        for alternative in sacrifices:
            chosen = targets[alternative['object']['card']]
            with game.clone() as branch:
                observer = ChoiceBlunders()
                assert observer.observe(raw, source='policy', actions=[alternative], seq=1) is None
                end = apply_action(branch, raw, alternative)
                event = observer.observe(end, source='policy', actions=[], seq=2)
                if chosen['power'] == 2:
                    assert event['kind'] == 'sacrifice_stronger_token'
                    assert event['alternative'] in sacrifices
                else:
                    assert chosen['power'] == 1 and event is None
