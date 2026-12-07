from copy import deepcopy

from patchwork_automaton.replay.blunder_answers import HEXPROOF, INDESTRUCTIBLE, answer_context, classify_answer


def permanent(name='Llanowar Elves', *, seat='P1', generation=1, keywords=0, card_id=3):
    return dict(id=card_id, card=name, name=name, owner=seat, controller=seat, zone='Battlefield',
                reference=dict(card=card_id, generation=generation), keywords=keywords, kinds=1, abilities=None)


def spell(name, seat, stack_id, card_id, targets=()):
    return dict(id=stack_id, kind='Spell', controller=seat, source=dict(
        id=card_id, card=name, object=dict(card=card_id, generation=2)),
        targets=list(targets), cast=dict(face='Normal', origin='Hand', method='Normal', caster=seat))


def bound(kind, value, obj=None):
    return dict(group=0, target={kind: value}, object=obj)


def analyze(name, target, *, stack=(), field=(), extra=None, on_commit=None):
    raw = dict(actor='P0', turn=2, step='Main1', objects=list(field), stack=list(stack), **(extra or {}))
    before = answer_context(raw, name)
    raw = deepcopy(raw)
    item = spell(name, 'P0', 50, 22, (target,))
    raw['stack'].append(item)
    if on_commit:
        on_commit(raw)
    return classify_answer(raw, item, {'answer_context': before})


def test_destroy_uses_effective_keyword_and_exact_object_at_both_boundaries():
    obj = permanent(keywords=INDESTRUCTIBLE)
    target = bound('Card', obj['id'], obj['reference'])
    assert analyze('Murder', target, field=[obj])['kind'] == 'destroy_indestructible'
    printed = permanent('Darksteel Colossus')
    assert analyze('Murder', target, field=[printed]) is None
    assert analyze('Exorcise', target, field=[obj]) is None
    assert analyze('Murder', bound('Card', obj['id'], dict(card=3, generation=2)), field=[obj]) is None
    assert analyze('Murder', target, field=[obj], on_commit=lambda r: r['objects'][0].update(keywords=0)) is None
    assert analyze('Murder', target, field=[obj, permanent('Valley Floodcaller', seat='P0', card_id=8)]) is None


def test_counter_reports_printed_grant_and_bound_uncounterability():
    intrinsic = spell('Curator of Destinies', 'P1', 8, 14)
    target = bound('Spell', 14, intrinsic['source']['object'])
    assert analyze('Essence Scatter', target, stack=[intrinsic])['kind'] == 'counter_uncounterable'
    assert analyze('Essence Scatter', bound('Spell', 14, dict(card=14, generation=9)), stack=[intrinsic]) is None
    ordinary = spell('Llanowar Elves', 'P1', 8, 14)
    assert analyze('Essence Scatter', target, stack=[ordinary]) is None
    extra = dict(uncounterable_spell_ids=[8])
    assert analyze('Essence Scatter', target, stack=[ordinary], extra=extra)['kind'] == 'counter_uncounterable'
    cave = permanent('Cavern of Souls', card_id=9)
    assert analyze('Essence Scatter', target, stack=[ordinary], field=[cave]) is None
    giver = permanent('Chimil, the Inner Sun', card_id=9)
    assert analyze('Essence Scatter', target, stack=[ordinary], field=[giver])['kind'] == 'counter_uncounterable'
    giver['abilities'] = dict(printed=False, grants=[])
    assert analyze('Essence Scatter', target, stack=[ordinary], field=[giver]) is None
    assert analyze('Three Steps Ahead', target, stack=[intrinsic]) is None


def test_fizzling_counter_requires_every_bound_target_to_be_illegal():
    obj = permanent(seat='P0')
    old = bound('Card', obj['id'], obj['reference'])
    removal = spell('Murder', 'P1', 8, 14, [old])
    target = bound('Spell', 14, removal['source']['object'])
    assert analyze('Negate', target, stack=[removal])['kind'] == 'counter_fizzling_spell'
    assert analyze('Negate', target, stack=[removal], field=[permanent(seat='P0', generation=2)])['kind'] == 'counter_fizzling_spell'
    assert analyze('Negate', target, stack=[removal], field=[obj]) is None
    assert analyze('Negate', target, stack=[removal], field=[permanent(seat='P0', keywords=HEXPROOF)])['kind'] == 'counter_fizzling_spell'
    assert analyze('Negate', target, stack=[removal], field=[permanent(seat='P1', keywords=HEXPROOF)]) is None
    multi = spell('Fire Magic', 'P1', 8, 14, [old, bound('Player', 'P0')])
    assert analyze('Negate', target, stack=[multi], field=[permanent(seat='P0', generation=2)]) is None
    # No targets, a hidden-zone target without positive invalidity evidence,
    # and target loss occurring only after announcement all abstain.
    assert analyze('Negate', target, stack=[spell('Day of Judgment', 'P1', 8, 14)]) is None
    assert analyze('Negate', target, stack=[spell('Reanimate', 'P1', 8, 14, [old])]) is None
    assert analyze('Negate', target, stack=[removal], field=[obj], on_commit=lambda r: r.update(objects=[])) is None


def test_countering_enemy_counter_with_departed_stack_target():
    foe = spell('Negate', 'P1', 8, 14, [bound('Stack', 2)])
    target = bound('Spell', 14, foe['source']['object'])
    assert analyze('Negate', target, stack=[foe])['kind'] == 'counter_fizzling_spell'
    backing = spell('Murder', 'P0', 2, 25)
    assert analyze('Negate', target, stack=[backing, foe]) is None
