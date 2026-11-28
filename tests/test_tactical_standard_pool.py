from pathlib import Path
import tempfile
import unittest

from patchwork_automaton.replay.tactical_standard_pool import (
    standard_combat_pool, standard_pool_provenance, standard_role_cards,
)


class StandardPoolTests(unittest.TestCase):
    def test_roles_legality_and_face_specific_costs(self):
        roles = standard_role_cards()
        cards = {c.name: c for c in roles}
        self.assertEqual(len(cards), len(roles))
        self.assertEqual(len(cards), standard_pool_provenance()['standard_cards'])
        self.assertGreater(len(cards), 5000)
        self.assertTrue(set(cards).isdisjoint({'Hill Giant', 'Goblin Piker', 'Gran-Gran', 'Heartfire Hero',
                                             'Badgermole Cub', 'Screaming Nemesis', 'Vivi Ornitier'}))
        adventure = cards['An Unexpected Party']
        self.assertEqual(adventure.mana_cost, '{2}{W}{W}')
        self.assertEqual(adventure.faces[1].name, 'At the Door')
        self.assertIn('{X}', adventure.faces[1].mana_cost)
        self.assertTrue(any('{X}' in c.mana_cost for c in roles))

    def test_intrinsic_keyword_and_active_ability_classification(self):
        creatures = {c.name: c for c in standard_combat_pool()}
        self.assertEqual(len(creatures), standard_pool_provenance()['fixed_stat_creatures'])
        for name, passive in [('Savannah Lions', True), ('Daring Thunder-Thief', True), ('Shivan Dragon', False),
                              ('Abhorrent Oculus', False)]:
            self.assertEqual(creatures[name].passive, passive)
        self.assertEqual(creatures['Shivan Dragon'].lands, ('Mountain',))
        self.assertEqual(creatures['Shrike Force'].combat_keywords, ('double strike', 'flying', 'vigilance'))
        self.assertGreaterEqual(sum(c.passive for c in creatures.values()), 300)
        self.assertEqual(len(standard_pool_provenance()['pool_sha256']), 64)

    def test_runtime_catalogue_must_match_projection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/'data').mkdir()
            (path/'data/catalogue-identities.json').write_text('{}')
            (path/'runtime-pin.json').write_text('{"revision":"other","files":{"data/catalogue-identities.json":"wrong"}}')
            with self.assertRaisesRegex(ValueError, 'pinned RustMage'):
                standard_role_cards(path)
