"""Exercise real stack targets, modes, and resolution in the pinned RustMage runtime."""

from dataclasses import dataclass
import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.game_blunders import GameBlunders
from patchwork_automaton.replay.tactical_setup import (
    AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice,
)
from patchwork_automaton.replay.tactical_standard_pool import standard_role_cards


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))
BEAR = 'Bear Cub'
SPACECRAFT = 'Wurmwall Sweeper'
VEHICLE = 'Gastal Thrillroller'
FLYER = 'Leonin Skyhunter'
INDESTRUCTIBLE = 'Hazoret, Godseeker'
DEATH_PAYOFF = 'Vengeful Bloodwitch'
OTHER_ARTIFACT = 'Soul-Guide Lantern'
OMEN_CARD = 'Purging Stormbrood'
OMEN_FACE = 'Absorb Essence'


@dataclass(frozen=True)
class Scenario:
    spell: str
    board: tuple[tuple[str, ...], tuple[str, ...]]
    expected: str | None
    target: tuple[str, str] | None = None
    mode: int | None = None
    omen: str | None = None
    x: int | None = None


def _play(case):
    catalogue = {card.name: card for card in standard_role_cards(RUNTIME)}
    hands = [[case.spell, *case.board[0]], list(case.board[1])]
    palettes = [tuple(dict.fromkeys(land for name in hand for land in catalogue[name].lands)) or ('Forest',)
                for hand in hands]
    if case.omen is not None:
        palettes[0] += ('Plains',)
    spell_face = case.omen or case.spell
    announce = 'AnnounceOmen' if case.omen is not None else 'AnnounceCast'
    decks = opening_decks(RUNTIME, 663, 'P0', hands, palettes)
    observer = GameBlunders()
    cast = None
    committed = None
    target_selected = False
    with open_game(RUNTIME, Setup(663, 'P0', decks, [], {})) as (game, raw):
        for seq in range(500):
            objects = {o['id']: o for o in raw['objects']}
            field = [o for o in objects.values() if o['zone'] == 'Battlefield']
            actor = raw['actor']
            menu = raw['actions']
            if raw['stack'] and (item := raw['stack'][-1])['kind'] == 'Spell' and item['source']['card'] == spell_face:
                committed = item
                if case.target is not None:
                    target = objects[item['targets'][0]['target']['Card']]
                    assert (target['controller'], target['name']) == case.target
            if committed is not None and not raw['stack'] and raw['decision'] == 'priority':
                if case.omen:
                    assert cast not in objects or objects[cast]['zone'] == 'Library'
                else:
                    assert objects[cast]['zone'] == 'Graveyard'
                observer.observe(raw, seq=seq, source='endpoint', actions=[])
                return committed, field, observer.result()['events']

            def option(kind, name=None):
                return next((a for a in menu if a['kind'] == kind
                             and (name is None or objects[a['card']]['name'] == name)), None)

            decision = raw['decision']
            move = None
            if decision == 'pay_costs':
                move = AUTO_PAY
            elif option('ChooseMode') is not None and case.mode is not None:
                move = next(a for a in menu if a['kind'] == 'ChooseMode' and a['mode'] == case.mode)
            elif option('ChooseX') is not None and case.x is not None:
                # The menu samples the domain, while RustMage accepts any legal value in it.
                move = dict(kind='ChooseX', value=case.x)
            elif decision == 'targets' and cast is not None and case.target is not None and committed is None:
                if target_selected:
                    move = option('FinishTargets')
                else:
                    move = next((a for a in menu if a['kind'] == 'ChooseTarget' and 'Card' in a['target']
                                 and (o := objects[a['target']['Card']])['zone'] == 'Battlefield'
                                 and (o['controller'], o['name']) == case.target), None)
                    target_selected = move is not None
                if any(a['kind'] == 'ChooseTarget' for a in menu):
                    assert move is not None, (case, menu)
            elif decision == 'priority' and actor == raw['active'] and raw['step'] == 'Main1' and not raw['stack']:
                side = int(actor[1])
                available = [o for o in field if o['controller'] == actor and o['kinds'] & 2 and not o['tapped']]
                land_drops = [a for a in menu if a['kind'] == 'PlayLand']
                if land_drops:
                    move = min(land_drops, key=lambda a: sum(o['name'] == objects[a['card']]['name'] for o in available))
                else:
                    for name in case.board[side]:
                        if len(available) >= catalogue[name].mana_value and (
                            set(catalogue[name].lands) <= {o['name'] for o in available}
                        ):
                            move = option('AnnounceCast', name)
                            if move is not None:
                                break
                    if move is None and actor == 'P0' and all(
                        (f'P{seat}', name) in {(o['controller'], o['name']) for o in field}
                        for seat, board in enumerate(case.board) for name in board
                    ) and len(available) >= catalogue[case.spell].mana_value + (case.x or 0):
                        move = option(announce, case.spell)
                        if move is not None:
                            cast = move['card']

            if move is None:
                for fallback in ('Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'FinishTargets', 'Pass'):
                    move = option(fallback)
                    if move is not None:
                        break
            move = move or setup_choice(raw)
            assert move is not None, (case, decision, menu)
            observer.observe(raw, seq=seq, actions=[move], source='automatic' if move == AUTO_PAY else 'policy')
            raw = apply_action(game, raw, move)
    raise AssertionError(f'Could not finish native replay for {case}')


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize('case', [
    Scenario('Rig for War', ((BEAR,), (BEAR,)), 'pump_opposing_creature', ('P1', BEAR)),
    Scenario('Rig for War', ((BEAR,), (BEAR,)), None, ('P0', BEAR)),
    Scenario('Beyond the Quiet', ((BEAR,), ()), 'empty_creature_sweeper'),
    Scenario('Beyond the Quiet', ((BEAR,), (SPACECRAFT,)), None),
    Scenario('Beyond the Quiet', ((BEAR,), (OTHER_ARTIFACT,)), 'empty_creature_sweeper'),
    Scenario('Vote Out', ((BEAR,), (BEAR,)), 'remove_own_creature', ('P0', BEAR)),
    Scenario('Vote Out', ((BEAR,), (BEAR,)), None, ('P1', BEAR)),
    Scenario('Vote Out', ((BEAR, DEATH_PAYOFF), (BEAR,)), None, ('P0', BEAR)),
    Scenario('Vote Out', ((INDESTRUCTIBLE,), (BEAR,)), None, ('P0', INDESTRUCTIBLE)),
    Scenario('Bombard', ((BEAR,), (BEAR,)), 'remove_own_creature', ('P0', BEAR)),
    Scenario('Bombard', ((BEAR,), (BEAR,)), None, ('P1', BEAR)),
    Scenario('Bombard', ((INDESTRUCTIBLE,), (BEAR,)), None, ('P0', INDESTRUCTIBLE)),
    Scenario("Sarkhan's Resolve", ((BEAR,), (FLYER,)), 'pump_opposing_creature', ('P1', FLYER), 0),
    Scenario("Sarkhan's Resolve", ((BEAR,), (FLYER,)), None, ('P0', BEAR), 0),
    Scenario("Sarkhan's Resolve", ((FLYER,), (FLYER,)), 'remove_own_creature', ('P0', FLYER), 1),
    Scenario("Sarkhan's Resolve", ((FLYER,), (FLYER,)), None, ('P1', FLYER), 1),
    Scenario('Emergency Eject', ((BEAR,), (BEAR,)), None, ('P0', BEAR)),
    Scenario(OMEN_CARD, ((BEAR,), (BEAR,)), 'pump_opposing_creature', ('P1', BEAR), omen=OMEN_FACE),
    Scenario(OMEN_CARD, ((BEAR,), (BEAR,)), None, ('P0', BEAR), omen=OMEN_FACE),
], ids=[
    'two-keywords-opponent-pump', 'two-keywords-friendly-pump', 'creature-and-spacecraft-empty-sweep',
    'opposing-noncreature-spacecraft', 'opposing-artifact-outside-sweep', 'convoke-self-removal', 'convoke-opposing-removal',
    'convoke-friendly-death-payoff', 'indestructible-friendly-destroy', 'lethal-friendly-damage',
    'lethal-enemy-damage', 'indestructible-friendly-damage', 'chosen-pump-mode-on-enemy', 'chosen-pump-mode-on-friend',
    'chosen-removal-mode-on-friend', 'chosen-removal-mode-on-enemy', 'compensated-self-removal',
    'omen-pump-on-enemy', 'omen-pump-on-friend',
])
def test_native_spell_effect_blunder(case):
    item, field, events = _play(case)
    if case.mode is not None:
        assert item['mode'] == case.mode
    if case.spell == 'Beyond the Quiet':
        assert not {BEAR, SPACECRAFT} & {o['name'] for o in field}
        if OTHER_ARTIFACT in case.board[1]:
            assert any(o['name'] == OTHER_ARTIFACT and o['controller'] == 'P1' for o in field)
    if case.omen:
        assert item['cast']['face'] == 'Omen'
        assert item['cast']['physical_card'] == f'{case.spell} // {case.omen}'
    if case.target:
        object_id = item['targets'][0]['target']['Card']
        outcome = next((o for o in field if o['id'] == object_id), None)
        if case.spell == 'Rig for War' or case.mode == 0:
            assert outcome['power'] == 5
        elif case.omen:
            assert outcome['power'] == 4
        elif case.target[1] == INDESTRUCTIBLE:
            assert outcome is not None
            assert outcome['damage'] == (4 if case.spell == 'Bombard' else 0)
        else:
            assert outcome is None
    if case.spell == 'Emergency Eject':
        assert any((o.get('token') or {}).get('subtypes') == 'Lander' and o['controller'] == 'P0' for o in field)
    assert [e['kind'] for e in events] == ([case.expected] if case.expected else [])


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize('target_seat', ('P0', 'P1'))
def test_native_role_increases_the_attached_creatures_stats(target_seat):
    expected = 'pump_opposing_creature' if target_seat == 'P1' else None
    item, field, events = _play(Scenario('Become Brutes', ((BEAR,), (BEAR,)), expected, (target_seat, BEAR)))
    target_id = item['targets'][0]['target']['Card']
    assert len(item['targets']) == 1
    bear = next(obj for obj in field if obj['id'] == target_id)
    assert (bear['power'], bear['toughness']) == (3, 3)
    assert [event['kind'] for event in events] == ([expected] if expected else [])


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize(('enemy', 'enemy_survives', 'expected'), [
    ((), False, 'empty_creature_sweeper'),
    ((INDESTRUCTIBLE,), False, None),
    ((VEHICLE,), False, None),
    ((SPACECRAFT,), True, 'empty_creature_sweeper'),
])
def test_native_compound_sweep_strips_indestructible_and_respects_vehicle_filter(enemy, enemy_survives, expected):
    _, field, events = _play(Scenario('Spectacular Pileup', ((INDESTRUCTIBLE,), enemy), expected))
    assert not any(obj['name'] == INDESTRUCTIBLE for obj in field)
    assert any(obj['controller'] == 'P1' and obj['name'] in enemy for obj in field) is enemy_survives
    assert [event['kind'] for event in events] == ([expected] if expected else [])


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize('opposing_creature', (False, True))
def test_native_sweeper_with_engine_bound_mana_threshold(opposing_creature):
    enemy = (INDESTRUCTIBLE,) if opposing_creature else ()
    expected = None if opposing_creature else 'empty_creature_sweeper'
    item, field, events = _play(Scenario('Day of Black Sun', ((INDESTRUCTIBLE,), enemy), expected, x=2))
    assert item['x'] == 2
    assert not any(obj['name'] == INDESTRUCTIBLE for obj in field)
    assert [event['kind'] for event in events] == ([expected] if expected else [])


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize(('target', 'board', 'expected'), [
    (('P0', BEAR), ((BEAR,), (BEAR,)), 'remove_own_creature'),
    (('P1', BEAR), ((BEAR,), (BEAR,)), None),
    (('P0', INDESTRUCTIBLE), ((INDESTRUCTIBLE,), (BEAR,)), 'remove_own_creature'),
    (('P0', BEAR), ((BEAR, DEATH_PAYOFF), (BEAR,)), None),
])
def test_native_negative_counter_removal_uses_state_based_death(target, board, expected):
    item, field, events = _play(Scenario('Blight Rot', board, expected, target))
    victim = item['targets'][0]['target']['Card']
    assert not any(obj['id'] == victim for obj in field)
    assert [event['kind'] for event in events] == ([expected] if expected else [])


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native RustMage runtime')
@pytest.mark.parametrize(('mode', 'enemy', 'damage_to_survivors', 'expected'), [
    (0, (), {'P0': 0}, 'empty_creature_sweeper'),
    (1, (), {}, 'empty_creature_sweeper'),
    (0, (BEAR,), {'P0': 0, 'P1': 0}, 'empty_creature_sweeper'),
    (1, (BEAR,), {}, None),
    (0, ('Deadeye Duelist',), {'P0': 0, 'P1': 2}, None),
    (1, ('Deadeye Duelist',), {'P1': 0}, 'empty_creature_sweeper'),
])
def test_native_creature_subset_sweep_uses_committed_mode(mode, enemy, damage_to_survivors, expected):
    item, field, events = _play(Scenario('Caught in the Crossfire', ((BEAR,), enemy), expected, mode=mode))
    assert item['mode'] == mode
    assert {obj['controller']: obj['damage'] for obj in field if obj['kinds'] & 1} == damage_to_survivors
    assert [event['kind'] for event in events] == ([expected] if expected else [])
