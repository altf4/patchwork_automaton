import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.blunder_self_loss import OptionalSelfLoss


YES = dict(kind='ChooseOptional', accept=True)
NO = dict(kind='ChooseOptional', accept=False)
PAY = dict(kind='ChooseEntryLife', pay=True)
TAP = dict(kind='ChooseEntryLife', pay=False)


def board():
    player = dict(life=20, poison_counters=0, library_count=1, cards_drawn_this_turn=1)
    return dict(turn=7, step='End', decision='optional_effect', actor='P1', outcome=None,
                actions=[YES, NO], players=[dict(player), dict(player)], objects=[],
                resolving=dict(controller='P1', id=17, source=dict(card='Vaultguard Trooper'),
                               kind=dict(TriggeredAbility=dict(ability=0))))


def after(raw, *, winner='P0', life=20, poison=0, library=0, drawn=2):
    player = dict(life=life, poison_counters=poison, library_count=library, cards_drawn_this_turn=drawn)
    return dict(raw, actor=None, decision='terminal', outcome=dict(Winner=winner), players=[raw['players'][0], player])


def observe(raw, action, end, *, source='policy'):
    tracker = OptionalSelfLoss()
    assert tracker.observe(raw, source=source, actions=[action], seq=41) is None
    return tracker.observe(end, source='endpoint', actions=[], seq=42)


def test_mandatory_or_unconfirmed_draw_is_not_a_voluntary_loss():
    raw = board()
    event = observe(raw, YES, after(raw))
    assert event['seat'] == 'P1' and event['cause'] == 'overdraw'
    assert (event['draws_required'], event['library_before'], event['alternative']) == (2, 1, NO)
    assert observe(raw, NO, after(raw)) is None
    assert observe(raw, YES, after(raw), source='guard') is None
    assert observe(dict(raw, actions=[YES]), YES, after(raw)) is None
    assert observe(raw, YES, dict(after(raw), outcome=None)) is None
    assert observe(raw, YES, after(raw, winner='P1')) is None
    assert observe(raw, YES, after(raw, life=0)) is None
    assert observe(raw, YES, after(raw, poison=10)) is None
    assert observe(raw, YES, after(raw, drawn=1)) is None
    raw['players'][1]['library_count'] = 2
    assert observe(raw, YES, after(raw, drawn=3)) is None


def test_trigger_identity_and_dynamic_draw_amount():
    raw = board()
    raw['resolving']['source']['card'] = 'Armor Wars'
    artifact = dict(zone='Battlefield', controller='P1', kinds=16)
    raw['objects'] = [artifact, dict(artifact, controller='P0')]
    assert observe(raw, YES, after(raw)) is None
    raw['objects'].append(dict(artifact, kinds=17))
    assert observe(raw, YES, after(raw))['draws_required'] == 2
    # Solemn's entry trigger asks permission to search. Only its death trigger draws.
    raw['players'][1]['library_count'] = 0
    raw['resolving']['source']['card'] = 'Solemn Simulacrum'
    assert observe(raw, YES, after(raw, drawn=1)) is None
    raw['resolving']['kind'] = dict(TriggeredAbility=dict(ability=1))
    assert observe(raw, YES, after(raw, drawn=1))['cause'] == 'overdraw'


def test_optional_land_payment_needs_immediate_loss_and_available_decline():
    raw = dict(board(), decision='entry_life', entry_life=dict(card='Overgrown Tomb', cost=2),
               actions=[PAY, TAP], resolving=None)
    raw['players'][1]['life'] = 2
    event = observe(raw, PAY, after(raw, life=0))
    assert (event['kind'], event['cause'], event['alternative']) == ('optional_self_loss', 'life_payment', TAP)
    assert observe(raw, TAP, after(raw, life=0)) is None
    assert observe(dict(raw, actions=[PAY]), PAY, after(raw, life=0)) is None
    assert observe(raw, PAY, dict(after(raw, life=0), outcome=None)) is None
    raw['players'][1]['life'] = 3
    assert observe(raw, PAY, after(raw, life=0)) is None


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires schema-227 Direct runtime')
def test_native_decline_survives_and_optional_draw_two_decks_the_player():
    from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice

    hands = [['Abandon Attachments'], []]
    decks = opening_decks(RUNTIME, 602, 'P0', hands, ['Mountain', 'Forest'], size=(9, 30))
    with open_game(RUNTIME, Setup(602, 'P0', decks, [], {})) as (game, raw):
        for _ in range(100):
            if raw['decision'] == 'effect_choice':
                break
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            else:
                kinds = ['PlayLand']
                if raw['turn'] >= 3:
                    kinds.append('AnnounceCast')
                kinds.extend(['Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass', 'Discard'])
                move = next((a for kind in kinds for a in raw['actions'] if a['kind'] == kind), None) or setup_choice(raw)
            raw = apply_action(game, raw, move)
        assert raw['decision'] == 'effect_choice' and raw['players'][0]['library_count'] == 1
        decline = dict(kind='DeclineEffectPayment')
        with game.clone() as branch:
            survived = apply_action(branch, raw, decline)
            assert survived['outcome'] is None and survived['decision'] == 'priority'
            assert survived['players'][0]['library_count'] == 1
        pay = next(a for a in raw['actions'] if a['kind'] == 'Discard')
        end = apply_action(game, raw, pay)
        assert end['outcome'] == {'Winner': 'P1'}
        event = observe(raw, pay, end)
        assert event['seat'] == 'P0' and event['alternative'] == decline and event['draws_required'] == 2
