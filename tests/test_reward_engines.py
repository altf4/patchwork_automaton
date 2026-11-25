"""Regression examples use schema-227 native field names and object references."""
import unittest

from patchwork_automaton.replay.reward_engines import (
    AANG, APPA, ASCENSION, BAGGINSES, CONSTRUCT, CURIOSITY, DOC, SPECIALIST,
    EngineRewardTracker, engines_potential,
)


def card(ident, name, zone='Battlefield', seat='P0', **fields):
    stats = dict(kinds=1, power=1, toughness=1, keywords=0, tapped=False,
                 summoning_sick=False, damage=0, attacking=False,
                 counters=dict(stun=0), token=None, abilities=None)
    return dict(id=ident, name=name, owner=seat, controller=seat, zone=zone,
                reference=dict(card=ident, generation=1), **(stats | fields))


def token(ident, subtype, **fields):
    return card(ident, subtype + ' Token', token=dict(subtypes=subtype, factory_identity=subtype),
                **fields)


def view(objects=(), actions=(), **fields):
    players = [dict(life=20, mana=[0] * 6, cards_drawn_this_turn=0) for _ in range(2)]
    return dict(objects=list(objects), actions=list(actions),
                **(dict(active='P0', viewer='P0', actor='P0', decision='priority',
                        turn=3, step='Main1', revision=1, players=players, stack=[]) | fields))


def trigger(ident, name, index, seat='P0'):
    return dict(id=ident, controller=seat, source=dict(card=name),
                kind=dict(TriggeredAbility=dict(ability=index)))


class EngineTest(unittest.TestCase):
    def test_elemental_actual_cost_and_first_deployment(self):
        crab = card(1, 'Eddymurk Crab', 'Hand')
        lands = [card(i, 'Island', kinds=2) for i in (2, 3)]
        spells = [card(10 + i, 'Opt', 'Graveyard', kinds=8) for i in range(5)]
        menu = [dict(kind='AnnounceCast', card=1)] + [dict(kind='TapMana', card=i) for i in (2, 3)]
        frame = view([crab] + spells + lands, menu)
        tracker = EngineRewardTracker('izzet-spellementals')
        self.assertEqual(tracker.observe(frame), .5)
        frame['actions'] = []
        frame['revision'] += 1
        self.assertEqual(tracker.observe(frame), .5)
        crab['zone'] = 'Battlefield'
        frame['revision'] += 1
        self.assertEqual(tracker.observe(frame), 1.)
        crab['zone'] = 'Graveyard'
        frame['revision'] += 1
        self.assertEqual(tracker.observe(frame), 1.)

    def test_excludes_other_graveyard_adventure_and_unpayable_color(self):
        hearth = card(1, 'Hearth Elemental', 'Hand')
        grave = [card(10 + i, 'Opt', 'Graveyard', seat='P1', kinds=8) for i in range(5)]
        normal = dict(kind='AnnounceCast', card=1)
        frame = view([hearth] + grave, [normal])
        frame['players'][0]['mana'][3] = 1
        self.assertEqual(engines_potential('izzet-spellementals', frame), 0.)
        for obj in grave:
            obj['owner'] = 'P0'
        frame['actions'] = [dict(kind='AnnounceAdventure', card=1)]
        self.assertEqual(engines_potential('izzet-spellementals', frame), 0.)
        frame['actions'] = [normal]
        self.assertEqual(engines_potential('izzet-spellementals', frame), .5)
        frame['mana_lots'] = [dict(player='P0', restriction='ArtifactActivation', amounts=[0, 0, 0, 1, 0, 0])]
        self.assertEqual(engines_potential('izzet-spellementals', frame), 0.)

    def test_bant_missing_piece_and_ability_prohibition(self):
        aang = card(3, AANG, 'Exile')
        obs = view([card(1, DOC), card(2, APPA), aang])
        self.assertAlmostEqual(engines_potential('bant-airbending', obs), .30)
        obs['exile_permissions'] = [dict(object=aang['reference'], player='P0', airbend=True)]
        self.assertAlmostEqual(engines_potential('bant-airbending', obs), .45)
        obs['actions'] = [dict(kind='AnnounceAirbend', card=3, face='Normal')]
        self.assertEqual(engines_potential('bant-airbending', obs), .8)
        obs['objects'].append(card(4, 'Torpor Orb', seat='P1', kinds=16))
        self.assertAlmostEqual(engines_potential('bant-airbending', obs), .45)
        # Ordinary exile without a cast permission and opposing hidden objects are irrelevant.
        obs['objects'][0]['zone'] = 'Hand'
        obs['objects'][0]['owner'] = 'P1'
        obs['exile_permissions'] = []
        obs['actions'] = []
        self.assertAlmostEqual(engines_potential('bant-airbending', obs), .15)

    def test_bant_verified_partner_spell_and_real_ally(self):
        board = [card(1, DOC), card(2, APPA)]
        spell = dict(kind='Spell', id=64, controller='P0', source=dict(card=AANG),
                     cast=dict(method='Airbend', payment=[0] * 6))
        appa = trigger(65, APPA, 1)
        tracker = EngineRewardTracker('bant-airbending')
        obs = view(board, stack=[spell, appa])
        self.assertLess(tracker.observe(obs), 1.)
        obs.update(stack=[spell], objects=board + [token(10, 'Ally')], revision=2)
        self.assertEqual(tracker.observe(obs), 1.)
        obs.update(objects=[], stack=[], revision=3)
        self.assertEqual(tracker.observe(obs), 1.)
        for name, paid in [('Opt', 0), (ASCENSION, 2)]:
            tracker = EngineRewardTracker('bant-airbending')
            cast_spell = dict(spell, source=dict(card=name),
                              cast=dict(method='Airbend', payment=[paid] + [0] * 5))
            tracker.observe(view(board, stack=[cast_spell, appa]))
            self.assertLess(tracker.observe(view(board + [token(10, 'Ally')], revision=2)), 1.)

    def test_dimir_trigger_resolution_one_per_combat(self):
        tracker = EngineRewardTracker('dimir-midrange')
        own = trigger(11, CURIOSITY, 0)
        obs = view(stack=[own], step='CombatDamage')
        self.assertEqual(tracker.observe(obs), 0.)
        obs.update(stack=[], revision=2)
        self.assertEqual(tracker.observe(obs), 0.)   # Trigger was countered.
        obs.update(stack=[dict(own, id=12)], revision=3)
        tracker.observe(obs)
        obs.update(stack=[], revision=4)
        obs['players'][0]['cards_drawn_this_turn'] += 1
        self.assertEqual(tracker.observe(obs), .5)
        self.assertEqual(tracker.observe(obs), .5)
        obs.update(stack=[dict(own, id=13)], revision=5)
        tracker.observe(obs)
        obs.update(stack=[], revision=6)
        obs['players'][0]['cards_drawn_this_turn'] += 1
        self.assertEqual(tracker.observe(obs), .5)
        obs.update(step='Main2', revision=7)
        tracker.observe(obs)
        obs.update(step='CombatDamage', revision=8, stack=[own])
        tracker.observe(obs)
        obs.update(stack=[], revision=9)
        obs['players'][0]['cards_drawn_this_turn'] += 1
        self.assertAlmostEqual(tracker.observe(obs), 2/3)

    def test_jund_available_treasures_include_both_payoffs(self):
        treasure = token(3, 'Treasure', kinds=16)
        obs = view([card(1, SPECIALIST), card(2, BAGGINSES), treasure])
        self.assertEqual(engines_potential('jund-sacrifice', obs), .15)
        treasure['tapped'] = True
        self.assertEqual(engines_potential('jund-sacrifice', obs), 0.)
        obs['objects'].append(card(4, 'Umbral Collar Zealot'))
        self.assertEqual(engines_potential('jund-sacrifice', obs), .15)
        obs['players'][1]['life'] = 2
        self.assertEqual(engines_potential('jund-sacrifice', obs), 1.)

    def test_jund_token_budget_and_stack_burn_are_seat_specific(self):
        obs = view([
            card(1, SPECIALIST, seat='P1'), card(2, BAGGINSES, seat='P1'),
            token(3, 'Treasure', kinds=16, seat='P1'),
            token(4, 'Clue', kinds=16, seat='P1'),
            token(5, 'Clue', kinds=16, seat='P1'),
        ], viewer='P1', actor='P1')
        obs['players'][1]['mana'][2] = 1
        # One floating mana and one Treasure can pay for one of two Clues.
        self.assertAlmostEqual(engines_potential('jund-sacrifice', obs), .3)
        obs['objects'] = []  # Paid triggers survive removal of their sources.
        obs['stack'] = [trigger(10, SPECIALIST, 1, 'P1'), trigger(11, BAGGINSES, 1, 'P1'),
                        trigger(12, BAGGINSES, 1, 'P0')]
        self.assertAlmostEqual(engines_potential('jund-sacrifice', obs), .15)

    def test_dimir_does_not_credit_other_draw_or_skipped_observations(self):
        tracker = EngineRewardTracker('dimir-midrange')
        obs = view(viewer='P1', actor='P1', stack=[trigger(11, CURIOSITY, 0, 'P0')], step='CombatDamage')
        tracker.observe(obs)
        obs.update(stack=[], revision=2)
        obs['players'][1]['cards_drawn_this_turn'] += 1
        self.assertEqual(tracker.observe(obs), 0.)
        obs.update(stack=[trigger(12, CURIOSITY, 0, 'P1')], revision=3)
        tracker.observe(obs)
        obs.update(stack=[], revision=7)
        obs['players'][1]['cards_drawn_this_turn'] += 1
        self.assertEqual(tracker.observe(obs), 0.)

    def test_jeskai_exact_construct_and_safe_board(self):
        synth = card(1, 'Simulacrum Synthesizer', kinds=16)
        construct = card(2, 'Construct Token', token=dict(factory_identity=CONSTRUCT), kinds=17)
        obs = view([synth, construct])
        self.assertEqual(engines_potential('jeskai-artifacts', obs), 1.)
        construct['token']['factory_identity'] = 'other'
        self.assertEqual(engines_potential('jeskai-artifacts', obs), .4)
        obs['objects'] = [synth, card(5, 'Large Attacker', seat='P1', power=20)]
        self.assertEqual(engines_potential('jeskai-artifacts', obs), 0.)
