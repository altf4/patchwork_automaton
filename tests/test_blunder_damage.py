from patchwork_automaton.replay.blunder_damage import WastedDamage


def creature(name, number, toughness):
    return dict(name=name, id=number, owner='P1', controller='P1', zone='Battlefield',
                kinds=1, reference={'card': number, 'generation': 1}, power=2, toughness=toughness, damage=0)


def position():
    first = creature('Bear Cub', 10, 3)
    other = creature('Bear Cub', 11, 2)
    spell = dict(kind='Spell', id=30, controller='P0', source={'card': 'Shock'},
                 targets=[dict(target={'Card': 10}, object=first['reference'])])
    raw = dict(step='End', decision='targets', turn=2, active='P1', objects=[first, other], stack=[spell],
               actions=[dict(kind='ChooseTarget', target={'Card': target}) for target in (10, 11)])
    cast = dict(card_id=20, card='Shock', seat='P0', seq=2, turn=2, step='End', clear_stack=True)
    return first, other, spell, raw, cast


def test_end_step_damage_has_to_resolve_and_wear_off():
    first, other, spell, raw, cast = position()
    tracker = WastedDamage()
    tracker.target_menu(raw, [raw['actions'][0]], cast, announcing=True)
    tracker.commit(raw, spell, cast, 4)
    pass_ = [{'kind': 'Pass'}]
    assert tracker.advance(raw, 5, pass_) is None
    assert tracker.advance(dict(raw, stack=[], objects=[dict(first, damage=2), other]), 6, pass_) is None
    event = tracker.advance(dict(raw, turn=3, step='Upkeep', stack=[]), 7, pass_)
    assert event['kind'] == 'waste_nonlethal_damage'
    assert event['alternative'] == {'Card': 11}


def test_alternative_target_requires_proven_legality():
    _, _, spell, raw, cast = position()
    tracker = WastedDamage()
    raw['actions'].pop()
    tracker.target_menu(raw, raw['actions'], cast, announcing=True)
    tracker.commit(raw, spell, cast, 4)
    assert tracker._watch is None
