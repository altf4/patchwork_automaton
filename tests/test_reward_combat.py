import unittest

from patchwork_automaton.replay.card_vocabulary import KEYWORD_BITS
from patchwork_automaton.replay.reward_combat import combat_damage, combat_potential


def creature(identifier, seat, power, toughness, *keywords, **fields):
    return dict(dict(id=identifier, zone='Battlefield', name='Creature', kinds=1,
                     controller=seat, power=power, toughness=toughness, damage=0,
                     tapped=False, summoning_sick=False, attacking=False, counters={},
                     keywords=sum(1 << KEYWORD_BITS[k] for k in keywords)), **fields)


def view(*objects, active='P0', viewer='P0', step='Main1', decision='priority', life=(20, 20),
         **fields):
    return dict(objects=list(objects), step=step, decision=decision, active=active,
                viewer=viewer, players=[dict(life=value) for value in life], **fields)


class CombatRewardsTest(unittest.TestCase):
    def test_pressure_depends_on_life_and_includes_noncombat_loss(self):
        for life, expected in [(50, 0), (20, 0), (16, .2), (0, 1), (-10, 1)]:
            self.assertEqual(combat_potential('izzet-prowess', view(life=(life, 20), viewer='P1')),
                             expected)

    def test_hydra_trample_blocks_and_lethal_cap(self):
        hydra = creature(1, 'P0', 12, 12, 'trample')
        blocker = creature(2, 'P1', 2, 4)
        raw = view(hydra, blocker)
        self.assertEqual(combat_potential('mono-green-landfall', raw), .4)
        raw['players'][1]['life'] = 2
        self.assertEqual(combat_potential('mono-green-landfall', raw), 1)
        hydra['keywords'] = 0
        self.assertEqual(combat_potential('mono-green-landfall', raw), 0)

    def test_control_prices_lethal_and_looks_through_untap(self):
        threat = creature(1, 'P1', 6, 6, tapped=True, summoning_sick=True)
        raw = view(threat, life=(4, 20))
        self.assertEqual(combat_potential('four-color-control', raw), 0)
        threat['counters'] = {'stun': 1}
        self.assertEqual(combat_potential('four-color-control', raw), 1)
        self.assertEqual(combat_potential('four-color-control', view(life=(4, 20))), 1)
        threat.update(power=1, counters={})
        self.assertGreater(combat_potential('four-color-control', view(threat)), .99)

    def test_blockers_do_not_untap_before_opposing_turn(self):
        threat = creature(1, 'P1', 5, 5, tapped=True)
        blocker = creature(2, 'P0', 1, 1, tapped=True)
        self.assertEqual(combat_damage(view(threat, blocker), 'P1'), 5)
        self.assertEqual(combat_damage(view(threat, blocker, active='P1', step='Main2'), 'P1'), 0)

    def test_ready_attackers_only_and_evasion(self):
        threat = creature(1, 'P0', 5, 4, 'flying', summoning_sick=True)
        blocker = creature(2, 'P1', 4, 3)
        raw = view(threat, blocker)
        self.assertEqual(combat_damage(raw, 'P0'), 0)
        threat['keywords'] |= 1 << KEYWORD_BITS['haste']
        self.assertEqual(combat_damage(raw, 'P0'), 5)
        blocker['keywords'] = 1 << KEYWORD_BITS['reach']
        self.assertEqual(combat_damage(raw, 'P0'), 0)
        blocker['keywords'] |= 1 << KEYWORD_BITS["can't block"]
        self.assertEqual(combat_damage(raw, 'P0'), 5)

    def test_blocker_used_once_and_menace_requires_two(self):
        threat = creature(1, 'P0', 7, 4, 'menace')
        small = creature(2, 'P0', 2, 2)
        blocker = creature(3, 'P1', 1, 1)
        raw = view(threat, small, blocker)
        self.assertEqual(combat_damage(raw, 'P0'), 7)
        raw['objects'].append(creature(4, 'P1', 1, 1))
        self.assertEqual(combat_damage(raw, 'P0'), 2)

    def test_committed_combat_uses_actual_player_attacks_and_blocks(self):
        attacking = creature(1, 'P0', 2, 2, 'double strike', tapped=True, attacking=True)
        other = creature(2, 'P0', 10, 10)
        blocker = creature(3, 'P1', 1, 1)
        row = dict(card=1, defender={'Player': 'P1'}, blocked=False)
        raw = view(attacking, other, blocker, step='Blockers', attack_declarations=[row], blocks=[])
        self.assertEqual(combat_damage(raw, 'P0'), 4)
        raw['step'] = 'FirstStrikeDamage'
        self.assertEqual(combat_damage(raw, 'P0'), 2)
        row['blocked'] = True
        self.assertEqual(combat_damage(raw, 'P0'), 0)
        row.update(blocked=False, defender={'Planeswalker': {'object': 9}})
        self.assertEqual(combat_damage(raw, 'P0'), 0)

    def test_nonbattlefield_creatures_do_not_affect_forecast(self):
        self.assertEqual(combat_damage(view(creature(1, 'P1', 9, 9, zone='Hand')), 'P1'), 0)
        self.assertEqual(combat_damage(view(creature(1, 'P1', 9, 9, phased_out=True)), 'P1'), 0)

    def test_exact_declaration_options_and_partial_draft(self):
        first = creature(1, 'P0', 6, 4)
        second = creature(2, 'P0', 5, 5)
        guard = creature(3, 'P1', 1, 1)
        attacks = view(first, second, guard, step='Attackers', decision='attackers',
                       actions=[dict(kind='Attack', card=2)], attack_declarations=[
                           dict(card=1, defender={'Planeswalker': {'object': 9}}, blocked=False)])
        self.assertEqual(combat_damage(attacks, 'P0'), 0)
        guard['tapped'] = True
        self.assertEqual(combat_damage(attacks, 'P0'), 5)
        guard['tapped'] = False
        blocks = view(first, second, guard, viewer='P1', step='Blockers', decision='blockers',
                      actions=[dict(kind='Block', blocker=3, attacker=2)], attack_declarations=[
                          dict(card=i, defender={'Player': 'P1'}, blocked=False) for i in (1, 2)])
        self.assertEqual(combat_damage(blocks, 'P0'), 6)
        blocks['blocks'] = [(3, 1)]
        blocks['actions'] = [dict(kind='FinishBlockers')]
        self.assertEqual(combat_damage(blocks, 'P0'), 5)

    def test_mardu_successful_discard_payoffs(self):
        mako = creature(1, 'P0', 3, 3, name='Marauding Mako', counters={'plus_one': 2})
        bloodghast = creature(2, 'P0', 2, 1, name='Bloodghast', zone='Graveyard')
        moon = creature(3, 'P0', 1, 1, name='Moonshadow', counters={'minus_one': 6})
        raw = view(mako, bloodghast, moon)
        self.assertEqual(combat_potential('mardu-discard', raw), .25)
        bloodghast['zone'] = 'Battlefield'
        self.assertEqual(combat_potential('mardu-discard', raw), .5)
        moon.update(power=5, counters={'minus_one': 2})
        self.assertEqual(combat_potential('mardu-discard', raw), 1)

    def test_mardu_counts_payoff_pressure_after_full_board_blocks(self):
        mako = creature(1, 'P0', 3, 3, name='Marauding Mako', counters={'plus_one': 2})
        blocker = creature(2, 'P1', 1, 1)
        raw = view(mako, blocker)
        self.assertEqual(combat_potential('mardu-discard', raw), 0)
        raw['objects'].append(creature(3, 'P0', 8, 8))
        self.assertEqual(combat_potential('mardu-discard', raw), .25)
        mako['tapped'] = True
        self.assertEqual(combat_potential('mardu-discard', raw), 0)

    def test_orzhov_only_live_payoffs_and_sources(self):
        source = creature(1, 'P0', 1, 2, name='Hinterland Sanctifier')
        payoff = creature(2, 'P1', 2, 1, name='Starscape Cleric')
        raw = view(source, payoff)
        self.assertEqual(combat_potential('bw-lifegain', raw), .25)
        payoff.update(controller='P0', abilities={'printed': False})
        self.assertEqual(combat_potential('bw-lifegain', raw), .25)
        payoff['abilities'] = None
        self.assertEqual(combat_potential('bw-lifegain', raw), 1)
        source.update(zone='Graveyard')
        self.assertEqual(combat_potential('bw-lifegain', raw), .25)
