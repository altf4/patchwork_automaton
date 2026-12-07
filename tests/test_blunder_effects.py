import pytest

from patchwork_automaton.replay.blunder_effects import (
    classify_spell_blunder,
    spell_roles,
    supported_effect_cast,
)


def _permanent(object_id, controller, *, card='Bear Cub', kinds=1, counters=None, keywords=0):
    return dict(id=object_id, reference={'card': object_id, 'generation': 1},
                controller=controller, owner=controller, zone='Battlefield', kinds=kinds,
                card=card, name=card, keywords=keywords, toughness=2, counters=counters or {})


def _cast(name, target=None, *, mode=None, gift=None):
    targets = []
    if target is not None:
        if isinstance(target, str):
            targets.append({'target': {'Player': target}})
        else:
            targets.append({'target': {'Card': target['id']}, 'object': target['reference']})
    item = dict(kind='Spell', controller='P0', source={'card': name}, mode=mode, targets=targets)
    if gift is not None:
        item['cast'] = {'gift': gift}
    return item


def _check(item, current=(), before=(), options=()):
    cast = dict(clear_stack=True, field=list(before), seat='P0', effect_target_choices=options)
    match = classify_spell_blunder({'objects': list(current)}, item, cast)
    return match['kind'] if match else None


@pytest.mark.parametrize(('before', 'current'), [
    (('Spacecraft',), ()),
    ((), ('Spacecraft',)),
    (('Unknown',), ()),
    ((), ('Unknown',)),
])
def test_beyond_the_quiet_checks_both_snapshots_for_any_possible_affected_type(before, current):
    ships = {'Spacecraft': 'Wurmwall Sweeper', 'Unknown': 'uncatalogued artifact'}

    def board(keys):
        return [_permanent(2, 'P1', card=ships[key], kinds=16) for key in keys]

    assert _check(_cast('Beyond the Quiet'), board(current), board(before)) is None


def test_gift_branch_and_targeted_sweeper():
    starfall = _cast('Starfall Invocation', gift='Declined')
    assert _check(starfall) == 'empty_creature_sweeper'
    promised = _cast('Starfall Invocation', gift={'Promised': {'beneficiary': 'P1'}})
    assert not supported_effect_cast(promised)
    assert _check(promised) is None

    shrink = _cast('Wail of War', 'P1', mode=0)
    assert _check(shrink) == 'empty_creature_sweeper'
    assert _check(shrink, before=[_permanent(2, 'P1')]) is None
    assert _check(_cast('Wail of War', mode=1)) is None


def test_caster_draw_rider_requires_an_equivalent_legal_alternative():
    own, opposing = _permanent(1, 'P0'), _permanent(2, 'P1')
    board = (own, opposing)
    strike = _cast('Rebellious Strike', opposing)
    assert _check(strike, current=board, before=board) is None
    assert _check(strike, current=board, before=board, options=({'Card': own['id']},)) == 'pump_opposing_creature'


def test_untap_rider_requires_the_same_untapped_target_at_both_snapshots():
    enemy = dict(_permanent(1, 'P1'), tapped=False)
    tapped = dict(enemy, tapped=True)
    launch = _cast('Pillar Launch', enemy)
    assert _check(launch, current=[enemy], before=[enemy]) == 'pump_opposing_creature'
    assert _check(launch, current=[tapped], before=[enemy]) is None
    assert _check(launch, current=[enemy], before=[tapped]) is None


@pytest.mark.parametrize('protective_traits', [
    {'keywords': 8192},
    {'counters': {'named': [['Shield', 1]]}},
])
def test_self_destruction_abstains_when_the_target_would_stay(protective_traits):
    own = _permanent(1, 'P0', **protective_traits)
    assert _check(_cast('Vote Out', own), current=[own], before=[own]) is None


@pytest.mark.parametrize(('toughness', 'damage', 'keywords', 'shield', 'expected'), [
    (4, 0, 8192, 1, 'remove_own_creature'),
    (5, 0, 0, 0, None),
    (5, 1, 0, 0, 'remove_own_creature'),
    (5, 1, 8192, 0, None),
    (5, 1, 0, 1, 'remove_own_creature'),
])
def test_negative_counters_distinguish_zero_toughness_from_lethal_damage(toughness, damage, keywords, shield, expected):
    counters = {'named': [['Shield', shield]]}
    own = dict(_permanent(1, 'P0', counters=counters, keywords=keywords), toughness=toughness, damage=damage)
    item = _cast('Blight Rot', own)
    assert _check(item, current=[own], before=[own]) == expected


def test_negative_counter_proof_abstains_when_rustmage_has_a_counter_replacement():
    own = _permanent(1, 'P0')
    replacement = _permanent(2, 'P0', card='Doubling Season', kinds=32)
    board = [own, replacement]
    assert _check(_cast('Blight Rot', own), current=board, before=board) is None


def test_negative_counters_respect_a_typed_destruction_replacement_on_the_same_side():
    own = dict(_permanent(1, 'P0', counters={'plus_one': 5}), toughness=5, damage=1)
    for seat, expected in [('P0', None), ('P1', 'remove_own_creature')]:
        surgeon = _permanent(2, seat, card='Dr. McCoy, Surly Surgeon')
        board = [own, surgeon]
        assert _check(_cast('Blight Rot', own), current=board, before=board) == expected


def test_sweep_with_damage_to_opposing_players_has_an_independent_effect():
    assert spell_roles('Soul Immolation') == frozenset({'sweeper'})
    assert _check(_cast('Soul Immolation')) is None


@pytest.mark.parametrize(('card', 'roles'), [
    ('Season of Gathering', {'pump'}),
    ('Glacial Dragonhunt', {'removal'}),
    ('Lithobraking', {'sweeper'}),
    ('Strategic Betrayal', {'removal'}),
    ("Sarkhan's Resolve", {'pump', 'removal'}),
    ('Absorb Essence', {'pump'}),
    ('Panic Altitude', set()),
    ('Royal Treatment', {'pump'}),
    ('Croaking Curse', set()),
    ('Cut In', {'removal'}),
    ('Curse of the Werefox', {'pump', 'removal'}),
    ('Water Wings', {'pump'}),
    ('Metamorphic Blast', set()),
    ('Betrayal at the Vault', {'removal'}),
    ('Nibelheim Aflame', {'sweeper'}),
])
def test_spell_roles_use_compiled_choices_and_trigger_recipes(card, roles):
    assert spell_roles(card) == frozenset(roles)
