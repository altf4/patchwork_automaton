"""Intent/legality checks for the separate ten-deck imitation teachers."""
import unittest

from patchwork_automaton.baselines.hartford import HartfordBaseline, PROFILES
from patchwork_automaton.baselines.standard import StandardAggro
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from test_standard_baselines import card, observation, chosen_action, ME, OTHER


class HartfordTeacherTests(unittest.TestCase):
    def test_exact_all_ten_coverage_and_original_policy_still_rejects_new_decks(self):
        self.assertEqual(set(PROFILES), set(HARTFORD_DECKS))
        self.assertEqual(len(PROFILES), 10)
        for deck in HARTFORD_DECKS:
            self.assertEqual(HartfordBaseline(deck).deck_id, deck)
        with self.assertRaises(ValueError):
            HartfordBaseline('unknown')
        with self.assertRaises(ValueError):
            StandardAggro('dimir-midrange')

    def test_every_profile_deploys_its_named_engine_and_returns_offered_action(self):
        for deck, (basics, _, deployment) in PROFILES.items():
            with self.subTest(deck=deck):
                teacher = HartfordBaseline(deck)
                objects = [card(1, deployment[0], zone='hand'), card(2, 'Filler', zone='hand')]
                actions = [dict(kind='Pass'), dict(kind='AnnounceCast', card=2), dict(kind='AnnounceCast', card=1)]
                selected = chosen_action(teacher, observation(actions, objects=objects))
                self.assertEqual(selected, actions[-1])
                # Deck-colored entry choice fills its missing color.
                existing = card(3, basics[0], kinds=2)
                target = basics[1] if len(basics) > 1 else basics[0]
                actions = [dict(kind='ChooseEntryValue', value={'BasicLandType': x}) for x in basics]
                self.assertEqual(chosen_action(teacher, observation(actions, objects=[existing], kind='entry_value')),
                                 dict(kind='ChooseEntryValue', value={'BasicLandType': target}))

    def test_private_hand_mulligan_works_for_all_ten(self):
        for deck in HARTFORD_DECKS:
            for lands, expected in ((0, 'Mulligan'), (2, 'Keep'), (7, 'Mulligan')):
                hand = [card(i, 'Forest' if i < lands else 'Llanowar Elves', kinds=2 if i < lands else 1, zone='hand') for i in range(7)]
                state = observation([dict(kind='Keep'), dict(kind='Mulligan')], objects=hand, kind='mulligan')
                self.assertEqual(chosen_action(HartfordBaseline(deck), state)['kind'], expected)

    def test_counter_enemy_spell_but_never_our_own_spell(self):
        teacher = HartfordBaseline('dimir-midrange')
        for controller, expected in ((OTHER, 'AnnounceCast'), (ME, 'Pass')):
            actions = [dict(kind='Pass'), dict(kind='AnnounceCast', card=1)]
            state = observation(actions, objects=[card(1, 'Spell Snare', zone='hand', kinds=8),
                card(2, 'Mossborn Hydra', zone='stack', controller=controller)], active=OTHER, stack=[{'controller': controller.value}])
            self.assertEqual(chosen_action(teacher, state)['kind'], expected)
        state = observation([dict(kind='Pass'), dict(kind='AnnounceCast', card=1)],
                            objects=[card(1, 'Spell Snare', zone='hand', kinds=8)])
        self.assertEqual(chosen_action(teacher, state)['kind'], 'Pass')

    def test_wider_removal_and_blink_target_sides(self):
        objects = [card(1, 'Llanowar Elves'), card(2, 'Mossborn Hydra', controller=OTHER)]
        actions = [dict(kind='ChooseTarget', target={'Card': 1}), dict(kind='ChooseTarget', target={'Card': 2})]
        for source, expected in (('Shoot the Sheriff', 2), ('Requiting Hex', 2),
                                 ('Perilous Snare', 2), ('Airbender Ascension', 1),
                                 ('Appa, Steadfast Guardian', 1)):
            state = observation(actions, objects=objects, kind='targets', announcing={'source_card': source})
            self.assertEqual(chosen_action(HartfordBaseline('bant-airbending'), state)['target']['Card'], expected)

    def test_together_as_one_draws_for_self_then_damages_opponent(self):
        actions = [dict(kind='ChooseTarget', target={'Player': 'P1'}),
                   dict(kind='ChooseTarget', target={'Player': 'P0'})]
        for group, target in ((0, 'P0'), (1, 'P1')):
            state = observation(actions, kind='targets', announcing={'source_card': 'Together as One'}, targeting_group=group)
            self.assertEqual(chosen_action(HartfordBaseline('four-color-control'), state)['target']['Player'], target)
        state = observation(actions, kind='targets', announcing={'source_card': 'Duress'})
        self.assertEqual(chosen_action(HartfordBaseline('four-color-control'), state)['target']['Player'], 'P1')

    def test_no_self_removal_or_empty_board_sweeper(self):
        for spell in ('Shoot the Sheriff', 'Deadly Cover-Up'):
            actions = [dict(kind='Pass'), dict(kind='AnnounceCast', card=1)]
            state = observation(actions, objects=[card(1, spell, zone='hand', kinds=8), card(2, 'Llanowar Elves')])
            self.assertEqual(chosen_action(HartfordBaseline('four-color-control'), state)['kind'], 'Pass')

    def test_take_free_block_but_preserve_small_engine_from_futile_block(self):
        actions = [dict(kind='Block', blocker=1, attacker=2), dict(kind='FinishBlockers')]
        for ours, theirs, expected in (((4, 5), (2, 2), 'Block'), ((1, 1), (8, 8), 'FinishBlockers')):
            state = observation(actions, objects=[card(1, 'Engine', power=ours[0], toughness=ours[1]),
                card(2, 'Attacker', controller=OTHER, power=theirs[0], toughness=theirs[1])], kind='blockers', phase='declare_blockers', active=OTHER)
            self.assertEqual(chosen_action(HartfordBaseline('dimir-midrange'), state)['kind'], expected)

    def test_required_bad_block_when_engine_does_not_offer_finish(self):
        # A mandatory block, or completing a multi-blocker requirement, can
        # leave only losing trades. The finite legal actions are authoritative.
        objects = [card(1, 'Llanowar Elves', power=1, toughness=1),
                   card(2, 'Attacker', controller=OTHER, power=8, toughness=8),
                   card(3, 'Valuable Engine', power=2, toughness=2)]
        actions = [dict(kind='Concede'), dict(kind='Block', blocker=3, attacker=2),
                   dict(kind='Block', blocker=1, attacker=2)]
        for deck in HARTFORD_DECKS:
            with self.subTest(deck=deck):
                state = observation(actions, objects=objects, kind='blockers',
                                    phase='declare_blockers', active=OTHER)
                self.assertEqual(chosen_action(HartfordBaseline(deck), state), actions[-1])
                # Preserve the original successful choice when finishing is legal.
                state = observation(actions + [dict(kind='FinishBlockers')], objects=objects,
                                    kind='blockers', phase='declare_blockers', active=OTHER)
                self.assertEqual(chosen_action(HartfordBaseline(deck), state), dict(kind='FinishBlockers'))

    def test_required_block_does_not_override_existing_favorable_block(self):
        objects = [card(1, 'Llanowar Elves', power=1, toughness=1),
                   card(2, 'Attacker', controller=OTHER, power=3, toughness=3),
                   card(3, 'Large Blocker', power=4, toughness=5)]
        actions = [dict(kind='Block', blocker=1, attacker=2), dict(kind='Block', blocker=3, attacker=2)]
        state = observation(actions, objects=objects, kind='blockers', phase='declare_blockers', active=OTHER)
        self.assertEqual(chosen_action(HartfordBaseline('dimir-midrange'), state), actions[-1])

    def test_required_block_preserves_other_response_when_original_policy_succeeds(self):
        objects = [card(1, 'Llanowar Elves', power=1, toughness=1),
                   card(2, 'Attacker', controller=OTHER, power=8, toughness=8)]
        for other in (dict(kind='ChooseOptional', accept=True), dict(kind='OtherMandatorySelection')):
            actions = [dict(kind='Concede'), dict(kind='Block', blocker=1, attacker=2), other]
            state = observation(actions, objects=objects, kind='blockers', phase='declare_blockers', active=OTHER)
            # No FinishBlockers, but the old generic mandatory-choice handler
            # can answer. The recovery fallback must not replace that answer.
            self.assertEqual(chosen_action(HartfordBaseline('dimir-midrange'), state), other)

    def test_do_not_attack_small_creature_into_fatal_block_but_fly_over_ground(self):
        actions = [dict(kind='Attack', card=1), dict(kind='FinishAttackers')]
        for name, expected in (('Llanowar Elves', 'FinishAttackers'), ('Spyglass Siren', 'Attack')):
            state = observation(actions, objects=[card(1, name), card(2, 'Mossborn Hydra', controller=OTHER, power=8, toughness=8)], kind='attackers', phase='declare_attackers')
            self.assertEqual(chosen_action(HartfordBaseline('dimir-midrange'), state)['kind'], expected)

    def test_costs_prefer_recursive_own_card_and_opponent_discard_takes_value(self):
        actions = [dict(kind='ChooseAdditionalCost', object={'id': 1, 'incarnation': 0}),
                   dict(kind='ChooseAdditionalCost', object={'id': 2, 'incarnation': 0})]
        state = observation(actions, objects=[card(1, 'Bloodghast'), card(2, 'Smaug the Magnificent', power=6, toughness=6)], kind='additional_cost')
        self.assertEqual(chosen_action(HartfordBaseline('mardu-discard'), state)['object']['id'], 1)
        actions = [dict(kind='ChooseRevealedDiscard', object={'id': i, 'incarnation': 0}) for i in (1, 2)]
        state = observation(actions, objects=[card(1, 'Llanowar Elves', zone='hand', controller=OTHER),
            card(2, 'Smaug the Magnificent', zone='hand', controller=OTHER, power=6, toughness=6)], kind='revealed_discard')
        self.assertEqual(chosen_action(HartfordBaseline('mardu-discard'), state)['object']['id'], 2)

    def test_known_activation_is_allowed_unknown_repeatable_activation_is_not(self):
        actions = [dict(kind='Pass'), dict(kind='AnnounceActivate', card=1, ability=0, counter_payment={})]
        for name, expected in (('Repurposing Bay', 'AnnounceActivate'), ('Unknown Free Ability', 'Pass')):
            state = observation(actions, objects=[card(1, name, kinds=16)])
            self.assertEqual(chosen_action(HartfordBaseline('jeskai-artifacts'), state)['kind'], expected)

    def test_hand_deployment_is_not_treated_as_discard_and_behold_uses_public_card(self):
        actions = [dict(kind='ChooseHandCard', object={'card': i, 'incarnation': 0}) for i in (1, 2)]
        objects = [card(1, 'Llanowar Elves', zone='hand'),
                   card(2, 'Mossborn Hydra', zone='hand', power=8, toughness=8)]
        state = observation(actions, objects=objects, kind='hand_choice', hand_choice={'kind': 'DeployCreatures'})
        self.assertEqual(chosen_action(HartfordBaseline('mono-green-landfall'), state)['object']['card'], 2)
        objects[0] = card(1, 'Llanowar Elves')
        state = observation(actions, objects=objects, kind='hand_choice', hand_choice={'kind': 'Behold'})
        self.assertEqual(chosen_action(HartfordBaseline('mono-green-landfall'), state)['object']['card'], 1)

    def test_inherited_numeric_payment_stays_in_exact_offered_domain(self):
        domain = dict(required=[1, 1, 0, 1, 0, 0], available=[1, 1, 0, 3, 0, 0], generic=2)
        state = observation([dict(kind='Concede')], kind='pay_costs', mana=(1, 1, 0, 3, 0, 0),
                            mana_payment=domain, announcing={'source_card': 'Jeskai Revelation'})
        self.assertEqual(chosen_action(HartfordBaseline('four-color-control'), state),
                         dict(kind='PayCosts', payment=[1, 1, 0, 3, 0, 0]))


if __name__ == '__main__':
    unittest.main()
