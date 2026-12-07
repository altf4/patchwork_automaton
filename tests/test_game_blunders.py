import pytest

from patchwork_automaton.replay.game_blunders import GameBlunders


def card(name, card_id, seat, zone, kinds):
    return dict(id=card_id, name=name, card=name, controller=seat, owner=seat,
                reference=dict(card=card_id, generation=1), zone=zone, kinds=kinds)


def test_only_completed_voluntary_casts_count():
    observer = GameBlunders()
    hand = card('Murder', 7, 'P1', 'Hand', 8)
    creature = card('Llanowar Elves', 1, 'P1', 'Battlefield', 1)
    view = dict(actor='P1', turn=3, step='Main2', objects=[hand, creature], stack=[])
    cast = dict(kind='AnnounceCast', card=7)
    spell = dict(id=22, kind='Spell', source=dict(id=7, card='Murder'), controller='P1',
                 cast=dict(caster='P1', method='Normal', origin='Hand'),
                 targets=[dict(target={'Card': 1}, object=creature['reference'])])
    # A backed-up attempt and an automatic free cast cannot create a policy mistake.
    observer.observe(view, seq=0, source='policy', actions=[cast])
    observer.observe(dict(view, announcing=dict(source=dict(id=7))), seq=1,
                     source='policy', actions=[dict(kind='Cancel')])
    observer.observe(view, seq=2, source='automatic', actions=[cast])
    observer.observe(dict(view, stack=[spell]), seq=3, source='policy', actions=[dict(kind='Pass')])
    assert observer.result()['events'] == []
    # Some Direct priority menus commit a spell with a single Cast action.
    observer.observe(view, seq=4, source='policy', actions=[dict(kind='Cast', card=7)])
    spell = dict(spell, id=25)
    observer.observe(dict(view, actor='P0', stack=[spell]), seq=5, source='policy', actions=[dict(kind='Pass')])
    observer.observe(dict(view, stack=[spell]), seq=6, source='policy', actions=[dict(kind='Pass')])
    observer.observe(view, seq=7, source='endpoint', actions=[])
    event, = observer.result()['events']
    assert observer.result()['cast_coverage']['P1'] == dict(policy_casts=1, supported_casts=1)
    assert (event['kind'], event['seat'], event['seq'], event['commit_seq']) == ('remove_own_creature', 'P1', 4, 5)


def test_missing_frame_cannot_score_as_zero():
    with pytest.raises(ValueError, match='Nonconsecutive'):
        GameBlunders().observe({}, seq=1, source='endpoint', actions=[])
