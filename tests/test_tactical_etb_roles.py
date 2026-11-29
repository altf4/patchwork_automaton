"""Role admission for first-chapter and ETB battlefield removal."""
import unittest

from patchwork_automaton.replay.tactical_etb_roles import AWAKEN, etb_removal_roles
from patchwork_automaton.replay.tactical_standard_pool import standard_role_cards


class EntryRemovalRoleTests(unittest.TestCase):
    def setUp(self):
        self.roles = {r.card.name: r for r in etb_removal_roles()}

    def test_game_eleven_saga_and_opposing_controller_restrictions(self):
        awaken = self.roles[AWAKEN]
        self.assertEqual((awaken.kind, awaken.effect, awaken.target), ('chapter', 'destroy', 'nonland'))
        self.assertFalse(awaken.optional or awaken.opponent_only or awaken.other)
        self.assertEqual(awaken.card.lands, ('Island', 'Swamp', 'Forest'))

        vanity = self.roles["The Witch's Vanity"]
        self.assertEqual((vanity.kind, vanity.target, vanity.opponent_only, vanity.max_mana),
                         ('chapter', 'creature', True, 2))
        bahamut = self.roles['Summon: Bahamut']
        self.assertTrue(bahamut.optional)
        self.assertEqual((bahamut.kind, bahamut.effect, bahamut.target), ('chapter', 'destroy', 'nonland'))
        self.assertTrue(self.roles['Banishing Light'].opponent_only)
        self.assertFalse(self.roles['Anchovy & Banana Pizza'].opponent_only)
        sage = self.roles['Reclamation Sage']
        self.assertEqual((sage.kind, sage.effect, sage.target), ('etb', 'destroy', 'artifact_or_enchantment'))
        self.assertTrue(sage.optional_effect)
        self.assertFalse(sage.optional or sage.opponent_only)
        changeling = self.roles['Chomping Changeling']
        self.assertTrue(changeling.optional)
        self.assertFalse(changeling.optional_effect)

    def test_card_filters_survive_role_classification(self):
        glass = self.roles['Glass Casket']
        self.assertEqual((glass.target, glass.max_mana, glass.min_mana), ('creature', 3, None))
        self.assertTrue(self.roles['Super Villain Lockup'].tapped)
        self.assertTrue(self.roles['The Measure of a Man'].nontoken)
        stalker = self.roles['All-Fates Stalker']
        self.assertEqual((stalker.optional, stalker.excluded_subtype), (True, 'assassin'))
        fox = self.roles['Werefox Bodyguard']
        self.assertEqual((fox.other, fox.excluded_subtype), (True, 'fox'))
        jailer = self.roles['Earth Kingdom Jailer']
        self.assertEqual((jailer.min_mana, jailer.max_mana), (3, None))
        self.assertEqual(self.roles['Unidentified Hovership'].max_toughness, 5)
        self.assertEqual(self.roles['Chomping Changeling'].target, 'artifact_or_enchantment')

    def test_roles_are_broad_and_exclude_other_kinds_of_removal(self):
        candidates = etb_removal_roles()
        self.assertGreater(len(self.roles), 45)
        self.assertEqual(len(candidates), len(self.roles))
        self.assertEqual({r.effect for r in candidates}, {'destroy', 'exile'})
        self.assertEqual({r.kind for r in candidates}, {'chapter', 'etb'})
        # These all belong to the same frozen Standard pool.
        excluded = {'Murder', 'Sheltered by Ghosts', 'Aven Interrupter', 'Ambush Wolf',
                    'Mardu Siegebreaker', 'Korvold and the Noble Thief', 'Ghost of Illyria'}
        self.assertTrue(excluded <= {card.name for card in standard_role_cards()})
        self.assertFalse(excluded.intersection(self.roles))
