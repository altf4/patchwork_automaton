import json
import unittest

from patchwork_automaton.replay.tactical_coverage import DiversityAudit


def record(parent, part, structure, combination, cards, answers, actor='P0', starter='P0', variant='base'):
    return dict(parent_id=parent, family='combat', partition=part, variant=variant,
                diversity=dict(structure_group=structure, card_group=combination, roles=cards),
                solution=dict(status='verified', actor=actor, categories=answers),
                setup=dict(starting_player=starter))


class DiversityTests(unittest.TestCase):
    def test_reports_printed_creatures_on_verified_boards_once_per_parent(self):
        def board(parent, part, creatures, variant='base'):
            row = record(parent, part, parent, parent, ['Undeployed card'], ['attack'], variant=variant)
            row['diversity']['combat_creatures'] = [
                dict(name=name, power=p, toughness=t, abilities=abilities)
                for name, p, t, abilities in creatures]
            return row

        hawk = ('Hawk', 1, 1, ['Flying', 'Lifelink'])
        bat = ('Bat', 1, 1, ['Lifelink', 'Flying'])
        bear = ('Bear', 2, 2, [])
        lynx = ('Lynx', 1, 1, [])
        audit = DiversityAudit()
        audit.add(board('a', 'training', [hawk, bat, hawk, bear]))
        audit.add(board('a', 'training', [bear], variant='seat_swap'))
        audit.add(board('b', 'validation', [hawk, lynx]))
        audit.add(record('older', 'training', 'old', 'old', ['Legacy card'], ['attack']))
        report = audit.report()['families']['combat']
        total = report['all_partitions']['combat_creatures']
        self.assertEqual(total['independent_parents'], 2)
        self.assertEqual(total['distinct_creatures'], 4)
        self.assertAlmostEqual(total['effective_creature_count'], 25 / 7)
        self.assertEqual(total['creatures_in_one_parent'], 3)
        self.assertEqual(total['distinct_stat_lines'], 2)
        self.assertEqual(total['distinct_abilities'], 2)
        self.assertEqual(total['distinct_ability_combinations'], 2)
        self.assertEqual(total['distinct_stat_and_ability_combinations'], 3)
        self.assertEqual(total['by_printed_stats']['1/1'], dict(independent_parents=2, distinct_creatures=3))
        self.assertEqual(total['by_ability']['Flying'], dict(independent_parents=2, distinct_creatures=2))
        self.assertEqual(total['without_listed_abilities'], dict(independent_parents=2, distinct_creatures=2))
        held_out = report['by_partition']['validation']['combat_creatures']
        self.assertEqual(held_out['distinct_creatures'], 2)
        self.assertEqual(held_out['by_ability']['Lifelink']['distinct_creatures'], 1)
        self.assertNotIn('combat_creatures', report['by_partition']['test'])

    def test_counts_base_parents_by_family_split_answer_and_cards(self):
        audit = DiversityAudit()
        rows = [
            record('p1', 'training', 'structure1', 'combination1',
                   ['Bear', 'Bear', 'Plains', 'Forest', 'Snow-Covered Island'], ['attack', 'attack']),
            record('p1', 'training', 'alternate', 'combination1', ['Decoy'], ['hold'], variant='pressure'),
            record('p2', 'training', 'structure2', 'combination2', ['Bear', 'Hawk'], ['attack', 'hold'], 'P1'),
            record('p3', 'validation', 'structure1', 'combination2', ['Hawk'], ['hold'], 'P0', 'P1'),
        ]
        for row in [*rows, rows[0]]:
            audit.add(row)
        report = audit.report()
        self.assertEqual(report['independent_parents'], 3)
        family = report['families']['combat']
        total = family['all_partitions']
        self.assertEqual(total['distinct_role_cards'], 2)
        self.assertEqual(total['most_frequent_role_cards'], [
            dict(card=name, parents=2, parent_fraction=2/3) for name in ('Bear', 'Hawk')])
        self.assertEqual(total['by_accepted_answer']['attack'],
                         dict(parents=2, distinct_structures=2, distinct_card_combinations=2))
        self.assertEqual(total['by_accepted_answer']['hold'],
                         dict(parents=2, distinct_structures=2, distinct_card_combinations=1))
        self.assertEqual(total['actor_seats'], {'P0':2, 'P1':1})
        self.assertEqual(total['starting_seats'], {'P0':2, 'P1':1})
        self.assertEqual(total['actor_was_starting_player'], 1)
        self.assertEqual(total['structures_with_multiple_answer_sets'], 1)
        self.assertEqual(total['card_combinations_with_multiple_answer_sets'], 1)
        self.assertEqual(family['by_partition']['training']['structures_with_multiple_answer_sets'], 0)
        self.assertEqual(family['by_partition']['test']['independent_parents'], 0)
        with self.assertRaisesRegex(ValueError, 'multiple families or partitions'):
            audit.add(dict(rows[0], partition='validation'))

    def test_report_size_stays_bounded_with_unique_parents(self):
        audit = DiversityAudit()
        for i in range(5000):
            audit.add(record(f'parent-{i}', 'training', f'structure-{i}', f'combination-{i}',
                             [f'Role {i}'], ['attack']))
        report = audit.report()
        cell = report['families']['combat']['all_partitions']
        self.assertEqual(cell['distinct_structures'], 5000)
        self.assertEqual(cell['distinct_card_combinations'], 5000)
        self.assertEqual(cell['distinct_role_cards'], 5000)
        self.assertEqual(len(cell['most_frequent_role_cards']), report['top_role_cards_limit'])
        data = json.dumps(report)
        self.assertLess(len(data), 10000)
        self.assertNotIn('structure-4999', data)
