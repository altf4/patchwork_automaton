"""High-precision native stack rulings and intentional lookalikes."""
import unittest

from patchwork_automaton.replay.blunder_rules import classify_commit, source_definition, supported_cast


AWAKEN = 'Awaken the Honored Dead'


def permanent(name='Savannah Lions', seat='P0', number=1, kinds=1, **changes):
    return dict(id=number, name=name, controller=seat, owner=seat, zone='Battlefield', kinds=kinds,
                reference={'card': number, 'generation': 1}, damage=0, toughness=3) | changes


def spell(name, target=None, *, number=10, seat='P0', source=20, **changes):
    return dict(id=number, kind='Spell', source={'card': name, 'id': source}, controller=seat,
                targets=[] if target is None else [{'group': 0, 'target': target, 'object': None}]) | changes


def rule(item, field=(), other=(), **summary):
    objects = {obj['id']: obj for obj in field}
    targets = [dict(bound, object=bound['object'] or objects.get(bound['target'].get('Card'), {}).get('reference'))
               for bound in item['targets']]
    item = dict(item, targets=targets)
    raw = dict(stack=[*other, item], objects=list(field))
    cast = dict(clear_stack=not other, field=summary.pop('before', list(field)), seat=item['controller'])
    return classify_commit(raw, item, cast | summary)


class BlunderRulesTests(unittest.TestCase):
    def test_wire_token_identity_with_boolean_stack_facts(self):
        identity = '@token/59b66240bb98286822bcf47d'
        item = {'source': {'card': identity, 'facts': {'token': True}}}
        self.assertEqual(source_definition(item)['identity'], identity)

    def test_own_removal_checks_controller_ownership_zone_target_incarnation_and_side_effects(self):
        body = permanent()
        for name in ['Murder', 'Death in the Family', 'Stab', 'Shock', 'Bovine Intervention', 'Moment of Craving']:
            with self.subTest(name=name):
                result = rule(spell(name, {'Card': 1}), [body])
                if name in ['Murder', 'Death in the Family']:
                    self.assertEqual(result['kind'], 'remove_own_creature')
                else:
                    self.assertIsNone(result)
        murder = spell('Murder', {'Card': 1})
        for obj in [permanent(seat='P1'), body | {'owner': 'P1'}, body | {'zone':'Graveyard'},
                    permanent('Nine-Lives Familiar')]:
            self.assertIsNone(rule(murder, [obj]))
        self.assertIsNone(rule(murder, [body, permanent('Vengeful Bloodwitch', number=2)]))
        self.assertIsNone(rule(murder, [body, permanent('Pacifism', number=2, kinds=32, attached_to=body['reference'])]))
        murder['targets'][0]['object'] = {'card': 1, 'generation': 11}
        self.assertIsNone(rule(murder, [body]))
        self.assertEqual(rule(spell('Stab', {'Card': 1}), [body | {'damage': 1}])['kind'], 'remove_own_creature')

    def test_sweeper_uses_both_board_snapshots_and_relevant_payoffs(self):
        sweep = spell('Day of Judgment')
        field = [permanent('Hallowed Fountain', kinds=2), permanent('Pinnacle Starcage', number=2, kinds=16),
                 permanent('Multiversal Passage', number=3, seat='P1', kinds=2)]
        self.assertEqual(rule(sweep, field)['kind'], 'empty_creature_sweeper')
        self.assertEqual(rule(spell('Pyroclasm'), [permanent()])['kind'], 'empty_creature_sweeper')
        self.assertIsNone(rule(sweep, field, before=[*field, permanent(seat='P1', number=4)]))
        self.assertIsNone(rule(sweep, [permanent(seat='P1')], before=[]))
        self.assertIsNone(rule(sweep, [permanent('Vengeful Bloodwitch')]))
        self.assertIsNone(rule(sweep, [permanent('Firebending Student')]))
        self.assertIsNone(rule(spell('Worlds Within Worlds'), []))
        self.assertIsNone(rule(spell('Death Begets Life'), []))
        self.assertIsNone(rule(sweep, [], clear_stack=False))

    def test_counters_follow_spell_and_stack_references_and_beneficial_spells(self):
        field = [permanent('Authority of the Consuls', kinds=32)]
        for name in ('Savannah Lions', 'Llanowar Elves', 'Consult the Star Charts'):
            for target in ({'Spell': 22}, {'Stack': 3}):
                other = spell(name, number=3, source=22)
                self.assertEqual(rule(spell('Spell Snare', target), field, [other])['kind'], 'counter_own_spell')
        burn = spell('Shock', {'Player':'P1'}, number=3, source=22)
        self.assertEqual(rule(spell('Cancel', {'Stack': 3}), other=[burn])['kind'], 'counter_own_spell')
        for bad_target in [burn | {'controller':'P1'}, burn | {'kind': {'TriggeredAbility': {'ability':0}}},
                           spell('Day of Judgment', number=3, source=22), spell('Prismari Charm', number=3, source=22)]:
            self.assertIsNone(rule(spell('Cancel', {'Stack': 3}), other=[bad_target]))
        self.assertIsNone(rule(spell("An Offer You Can't Refuse", {'Stack': 3}), other=[burn]))
        self.assertIsNone(rule(spell('Spell Pierce', {'Stack': 3}), other=[burn]))
        self.assertIsNone(rule(spell('Cancel', {'Stack': 43}), other=[burn]))

    def test_pump_and_burn_require_an_uncompensated_wrong_recipient(self):
        self.assertEqual(rule(spell('Giant Growth', {'Card': 1}), [permanent(seat='P1')])['kind'],
                         'pump_opposing_creature')
        self.assertIsNone(rule(spell('Giant Growth', {'Card': 1}), [permanent()]))
        self.assertIsNone(rule(spell('Auspicious Arrival', {'Card': 1}), [permanent(seat='P1')]))
        self.assertEqual(rule(spell('Lightning Strike', {'Player': 'P0'}))['kind'], 'burn_self')
        self.assertIsNone(rule(spell('Lightning Strike', {'Player': 'P1'})))
        self.assertIsNone(rule(spell('Lightning Strike', {'Player': 'P0'}, source_keywords=64)))
        self.assertIsNone(rule(spell('Shock', {'Player': 'P0'}), [permanent('Bloodthirsty Conqueror', seat='P1')]))

    def test_forced_saga_target_is_attributed_to_specific_entry_and_cast_position(self):
        card = permanent(AWAKEN, kinds=32)
        item = spell(AWAKEN, {'Card': 1}, kind={'TriggeredAbility': {'ability': 0}}, source=1)
        lands = [permanent('Forest', number=2, kinds=2), permanent('Shipwreck Marsh', number=3, kinds=2, seat='P1')]
        self.assertEqual(rule(item, [card, *lands], only_lands=True)['kind'], 'self_destroying_entry')
        self.assertIsNone(rule(item, [card, *lands], only_lands=False))
        self.assertIsNone(rule(item, [card, *lands, permanent(seat='P1', number=4)], only_lands=True))
        self.assertIsNone(rule(item | {'kind':{'TriggeredAbility': {'ability': 1}}}, [card], only_lands=True))
        self.assertIsNone(rule(item | {'is_copy': True}, [card], only_lands=True))

    def test_recognized_committed_casts_do_not_count_untaken_alternatives_or_copies(self):
        self.assertTrue(supported_cast(spell(AWAKEN)))
        self.assertTrue(supported_cast(spell('Shoot the Sheriff')))
        self.assertFalse(supported_cast(spell('Fumigate')))
        self.assertFalse(supported_cast(spell('Murder', is_copy=True)))
        self.assertFalse(supported_cast(spell('Giant Growth', cast={'method': 'Overload'})))
