"""Regression coverage for evidence-dependent protection and evasion flags."""
import os
from pathlib import Path

import pytest

from patchwork_automaton.replay.blunder_windows import WindowBlunders
from patchwork_automaton.replay.game_blunders import GameBlunders
from patchwork_automaton.replay.tactical_setup import (
    AUTO_PAY, Setup, apply_action, open_game, opening_decks, setup_choice,
)


PASS = [{'kind': 'Pass'}]


def obj(name, cid, kind, seat='P0', zone='Battlefield', generation=3):
    return dict(name=name, id=cid, kinds=kind, keywords=0, controller=seat, owner=seat, zone=zone,
                reference=dict(card=cid, generation=generation))


def stack_item(source, entry, target, kind='Spell'):
    targets = [] if target is None else [dict(target={'Card': target['id']}, object=target['reference'])]
    return dict(kind=kind, id=entry, controller=source['controller'],
                source=dict(card=source['name'], id=source['id'], object=source['reference']), targets=targets)


def view(objects, stack, **overrides):
    data = dict(actor='P0', active='P0', turn=5, step='Main1', decision='priority', objects=objects, stack=stack,
                blocks=[], attack_declarations=[], keyword_effects=[])
    return dict(data, **overrides)


def grant(src, recipient, bit, restriction=False):
    return dict(recipient=recipient['reference'], origin={'Resolution': {'source': src['reference']}},
                keywords=0 if restriction else bit, rules=bit if restriction else 0, timestamp=1)


@pytest.mark.parametrize('response,removal,zone,bit,expected', [
    ('Dive Down', 'Day of Judgment', 'Graveyard', 4096, True),
    ('Adamant Will', 'Wander Off', 'Exile', 8192, True),
    ('Adamant Will', 'Day of Judgment', 'Graveyard', 8192, False),
    ('Dive Down', 'Wander Off', 'Exile', 4096, False),
])
def test_match_protection_to_the_actual_threat(response, removal, zone, bit, expected):
    observer = WindowBlunders()
    unit = obj('Savannah Lions', 3, 1)
    trick = obj(response, 4, 4, zone='Stack')
    foe = obj(removal, 5, 8, seat='P1', zone='Stack')
    threat = stack_item(foe, 9, unit if removal == 'Wander Off' else None)
    protection = stack_item(trick, 10, unit)
    before = view([unit], [threat, protection])
    after = view([unit], [threat], keyword_effects=[grant(trick, unit, bit)])
    end = view([obj('Savannah Lions', 3, 1, zone=zone, generation=4)], [])
    observer.advance(before, 1, 'policy', PASS)
    observer.commit(before, protection, dict(card=response, seat='P0', turn=5, step='Main1', seq=0), 1)
    assert observer.advance(after, 2, 'policy', PASS) == []
    events = observer.advance(end, 3, 'policy', PASS)
    assert [e['kind'] for e in events] == (['wrong_protection'] if expected else [])
    if expected:
        assert (events[0]['seq'], events[0]['evidence_seq'], events[0]['threat']) == (0, 3, removal)
    assert observer.advance(end, 4, 'endpoint', []) == []


@pytest.mark.parametrize('fate', ['no_grant', 'different_source', 'survived', 'other_incarnation', 'intervention'])
def test_protection_needs_both_observed_resolutions(fate):
    observer = WindowBlunders()
    unit = obj('Savannah Lions', 3, 1)
    trick = obj('Dive Down', 4, 4, zone='Stack')
    foe = obj('Day of Judgment', 5, 8, seat='P1', zone='Stack')
    threat, protection = stack_item(foe, 9, None), stack_item(trick, 10, unit)
    start = view([unit], [threat, protection])
    evidence = [] if fate == 'no_grant' else [grant(foe if fate == 'different_source' else trick, unit, 4096)]
    observer.advance(start, 1, 'policy', PASS)
    observer.commit(start, protection, dict(card='Dive Down', seat='P0', turn=5, step='Main1', seq=0), 1)
    later = [threat, protection, dict(id=11)] if fate == 'intervention' else [threat]
    assert not observer.advance(view([unit], later, keyword_effects=evidence), 2, 'policy', PASS)
    remaining = unit if fate == 'survived' else obj('Savannah Lions', 3, 1, zone='Graveyard',
                                                   generation=6 if fate == 'other_incarnation' else 4)
    assert not observer.advance(view([remaining], []), 3, 'policy', PASS)


@pytest.mark.parametrize('exception', [None, 'preblock', 'extra_combat', 'absent_grant', 'block_gone', 'already_granted'])
def test_paid_evasion_needs_a_committed_block_and_no_later_combat(exception):
    observer = WindowBlunders()
    unit, key, blocker = obj('Bear Cub', 3, 1), obj('Key to the Side-Door', 4, 16), obj('Bear Cub', 5, 1, seat='P1')
    board = [key, unit, blocker]
    combat = dict(step='Blockers', attack_declarations=[{'card': 3, 'blocked': exception != 'preblock'}], blocks=[[5, 3]])
    effect = grant(key, unit, 16384, restriction=True)
    ability = stack_item(key, 12, unit, {'ActivatedAbility': {'ability': 0}})
    if exception == 'already_granted':
        combat['keyword_effects'] = [effect]
    raw = view(board, [], **combat)
    observer.advance(raw, 0, 'policy', [dict(kind='Activate', card=4, ability=0)])
    observer.advance(dict(raw, stack=[ability]), 1, 'policy', PASS)
    after = dict(raw, keyword_effects=[] if exception == 'absent_grant' else [effect])
    if exception == 'block_gone':
        after['blocks'] = []
    assert not observer.advance(after, 2, 'policy', PASS)
    if exception == 'extra_combat':
        assert not observer.advance(dict(after, step='BeginCombat'), 3, 'policy', PASS)
    end = observer.advance(dict(after, turn=6, step='Upkeep'), 4, 'policy', PASS)
    assert [e['kind'] for e in end] == (['late_evasion'] if exception is None else [])


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@pytest.mark.skipif(not (RUNTIME / 'librustmage.so').is_file(), reason='Requires the pinned native Direct runtime')
@pytest.mark.parametrize('evasion', [False, True], ids=['wrath-beats-hexproof', 'evasion-after-block'])
def test_native_windows(evasion):
    hands = ([['Bear Cub', 'Key to the Side-Door'], ['Bear Cub']] if evasion
             else [['Savannah Lions', 'Dive Down'], ['Day of Judgment']])
    lands = [['Forest'], ['Forest']] if evasion else [['Plains', 'Island'], ['Plains']]
    setup = Setup(4, 'P0', opening_decks(RUNTIME, 4, 'P0', hands, lands), [], {})
    tracker = GameBlunders()
    with open_game(RUNTIME, setup) as (game, raw):
        for seq in range(350):
            objects = {o['id']: o for o in raw['objects']}
            field = [o for o in objects.values() if o['zone'] == 'Battlefield']
            actor = raw['actor']
            mana = sum(o['controller'] == actor and bool(o['kinds'] & 2) and not o['tapped'] for o in field)

            def option(kind, name=None):
                return next((a for a in raw['actions'] if a['kind'] == kind
                             and (name is None or objects[a['card']]['name'] == name)), None)

            move = None
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'targets':
                target = 'Bear Cub' if evasion else 'Savannah Lions'
                move = next((a for a in raw['actions'] if a['kind'] == 'ChooseTarget'
                             and (o := objects.get(a['target'].get('Card'))) is not None
                             and (o['name'], o['controller']) == (target, 'P0')), None)
            elif raw['decision'] == 'priority' and not raw['stack'] and actor == raw['active'] and raw['step'] == 'Main1':
                if not evasion and actor == 'P0' and not any(o['name'] == 'Plains' for o in field):
                    move = option('PlayLand', 'Plains')
                move = move or option('PlayLand')
                for name, cost in [('Bear Cub', 2), ('Key to the Side-Door', 1), ('Savannah Lions', 1)]:
                    if not move and mana >= cost:
                        move = option('AnnounceCast', name)
                if (not move and not evasion and mana >= 4 and any(o['name'] == 'Savannah Lions' for o in field)
                        and any(o['name'] == 'Island' and not o['tapped'] for o in field)):
                    move = option('AnnounceCast', 'Day of Judgment')
            elif raw['decision'] == 'priority' and raw['stack'] and actor == 'P0':
                if raw['stack'][-1]['source']['card'] == 'Day of Judgment':
                    move = option('AnnounceCast', 'Dive Down')
            elif (raw['decision'] == 'attackers' and actor == 'P0' and mana >= 2 and evasion
                  and sum(o['name'] == 'Bear Cub' for o in field) == 2 and any(o['name'] == 'Key to the Side-Door' for o in field)):
                move = option('Attack', 'Bear Cub')
            elif raw['decision'] == 'blockers' and actor == 'P1' and evasion:
                move = option('Block')
            elif raw['decision'] == 'priority' and evasion and raw['step'] == 'Blockers' and raw['blocks'] and mana >= 2:
                move = next((a for a in raw['actions'] if a['kind'] == 'AnnounceActivate' and a['ability'] == 0
                             and objects[a['card']]['name'] == 'Key to the Side-Door'), None)
            for kind in ('Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'FinishTargets', 'Pass'):
                move = move or option(kind)
            move = move or setup_choice(raw)
            assert move is not None, raw['decision']
            tracker.observe(raw, seq=seq, source='automatic' if move == AUTO_PAY else 'policy', actions=[move])
            if tracker.events:
                break
            raw = apply_action(game, raw, move)
    event, = tracker.events
    assert (event['kind'], event['card']) == (('late_evasion', 'Key to the Side-Door') if evasion
                                              else ('wrong_protection', 'Dive Down'))
    assert event['seq'] < event['commit_seq'] < event['evidence_seq']
