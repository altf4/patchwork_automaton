"""Coverage checks for role sampling across the pinned Standard inventory."""
import os
from pathlib import Path
import random
import unittest

from patchwork_automaton.replay.tactical_card_roles import creature_names, named_card, role_cards
from patchwork_automaton.replay.tactical_combat_roles import MATCHUPS, sample_combatants
from patchwork_automaton.replay.tactical_coverage import DiversityAudit
from patchwork_automaton.replay.tactical_dataset import describe_position, pin_card_pool
from patchwork_automaton.replay.tactical_planning import generate_planning
from patchwork_automaton.replay.tactical_setup import SetupRejected, replay_setup
from patchwork_automaton.replay.tactical_stack_choices import generate_stack_choice


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class CatalogueRoleTests(unittest.TestCase):
    def test_cards_are_chosen_by_stats_and_keyword_before_color(self):
        names = set()
        for seed in range(160):
            matchup = MATCHUPS[seed % len(MATCHUPS)]
            try:
                hands, lands, selected = sample_combatants(random.Random(seed), 0, 'attackers', matchup=matchup)
            except SetupRejected:
                continue
            self.assertEqual(selected, matchup)
            names.update(hands[0] + hands[1])
            for side in (0, 1):
                for name in hands[side]:
                    card = named_card(name)
                    self.assertTrue(card.passive)
                    self.assertTrue(set(card.lands) <= set(lands[side]))
            attacker, blocker = named_card(hands[0][0]), named_card(hands[1][0])
            if selected == 'larger_blocker':
                self.assertGreater(blocker.toughness, attacker.power)
                self.assertGreaterEqual(blocker.power, attacker.toughness)
            if selected == 'flying_vs_reach':
                self.assertIn('flying', attacker.combat_keywords)
                self.assertIn('reach', blocker.combat_keywords)
        self.assertGreater(len(names), 180)

    def test_broad_role_queries_have_multiple_substitutions(self):
        self.assertGreater(len(creature_names(closed=False)), 2000)
        for role, minimum in [('modal', 60), ('trick', 35), ('draw', 25),
                              ('reanimate', 6), ('disruption', 8), ('landfall', 20)]:
            with self.subTest(role=role):
                cards = role_cards(role)
                self.assertGreater(len(cards), minimum)
                self.assertEqual(len(cards), len({c.name for c in cards}))

    def test_admission_weight_and_holdout_audit_use_only_independent_parents(self):
        audit = DiversityAudit()
        def record(parent, partition, name):
            return dict(parent_id=parent, family='removal', partition=partition, variant='base',
                        setup=dict(starting_player='P1'), solution=dict(status='verified', actor='P0', categories=['cast']),
                        diversity=dict(structure_group='s', card_group='c', roles=[name],
                                       decision_card_roles={'source': [name]}))
        for n in range(10):
            audit.add(record(str(n), 'training', 'A' if n else 'B'))
        rare = audit.training_acceptance('removal', {'source': ['B']})
        common = audit.training_acceptance('removal', {'source': ['A']})
        self.assertEqual(rare, 1.)
        self.assertLess(common, rare)
        audit.add(record('v', 'validation', 'C'))
        self.assertEqual(common, audit.training_acceptance('removal', {'source': ['A']}))
        stats = audit.report()['families']['removal']['by_partition']['validation']
        self.assertEqual(stats['distinct_cards_absent_from_training'], 1)
        self.assertEqual(stats['decision_card_roles']['source']['distinct_cards_absent_from_training_role'], 1)

    @unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'requires the pinned RustMage runtime')
    def test_trigger_and_landfall_sources_survive_indirect_native_actions(self):
        trigger = generate_stack_choice(RUNTIME, 0, 'trigger_order')
        landfall = generate_planning(RUNTIME, 0, 'landfall')
        for setup in (trigger, landfall):
            with self.subTest(family=setup.tags['family']), replay_setup(RUNTIME, setup) as (_, raw):
                self.assertNotIn('decision_card_roles', describe_position(raw, setup))
                pin_card_pool(setup, RUNTIME)
                roles = describe_position(raw, setup)['decision_card_roles']
                if setup is trigger:
                    sources = {t['source']['card'] for t in raw['waiting_triggers']}
                    self.assertGreaterEqual(len(sources), 2)
                    self.assertEqual(set(roles['waiting trigger source']), sources)
                else:
                    payoff = setup.tags['landfall_payoff']
                    self.assertIn('landfall', named_card(payoff).oracle_text.lower())
                    self.assertEqual(roles['landfall_payoff'], [payoff])
                    self.assertIn('PlayLand', roles)
