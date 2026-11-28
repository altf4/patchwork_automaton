import os
from pathlib import Path
import unittest
from unittest.mock import patch

from patchwork_automaton.replay.tactical_dataset import describe_position, partition_for
from patchwork_automaton.replay.tactical_exchanges import generate_exchange, solve_exchange
from patchwork_automaton.replay.tactical_setup import replay_setup

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'requires the pinned Direct runtime')
class SecondSpellTests(unittest.TestCase):
    def test_second_spell_bonus_can_still_be_claimed_from_an_empty_spell_count(self):
        # Exercise a particular mechanism while preserving procedural boards.
        from patchwork_automaton.replay.tactical_exchanges import _choices
        def flashback_roles(role):
            options = _choices(role)
            if role == 'end_step_trick':
                return tuple(c for c in options if 'flashback' in c.keywords)
            return options
        with patch('patchwork_automaton.replay.tactical_exchanges._choices', side_effect=flashback_roles):
            setup = generate_exchange(RUNTIME, 4, 'second_spell')
        with replay_setup(RUNTIME, setup) as (game, raw):
            self.assertEqual(raw['players'][int(raw['actor'][1])]['spells_cast_this_turn'], 0)
            result = solve_exchange('second_spell', game, raw)
            self.assertEqual(result['categories'], ['AnnounceCast'])
            casts = [a['kind'] for a in result['witness'] if a['kind'] in ('AnnounceCast', 'AnnounceFlashback')]
            self.assertEqual(casts, ['AnnounceCast', 'AnnounceFlashback'])

    def test_third_spell_cannot_repeat_a_second_spell_reward(self):
        setup = generate_exchange(RUNTIME, 13, 'second_spell')
        with replay_setup(RUNTIME, setup) as (game, raw):
            self.assertEqual(raw['players'][int(raw['actor'][1])]['spells_cast_this_turn'], 2)
            self.assertEqual(solve_exchange('second_spell', game, raw)['categories'], ['Pass'])

    def test_each_holdout_contains_distinct_structures_with_opposite_answers(self):
        from collections import defaultdict
        by_part = defaultdict(list)
        seeds = (203, 30, 84, 210)
        for seed in seeds:
            setup = generate_exchange(RUNTIME, seed, 'second_spell')
            with replay_setup(RUNTIME, setup) as (game, raw):
                meta = describe_position(raw, setup)
                part = partition_for(meta['structure_group'], meta['card_group'])
                result = solve_exchange('second_spell', game, raw)
                self.assertEqual(result['status'], 'verified')
                by_part[part].append((meta['structure_group'], meta['card_group'], result['categories'][0]))
        for part in ('validation', 'test'):
            structure, cards, answers = zip(*by_part[part])
            self.assertEqual(len(set(structure)), 2)
            self.assertEqual(len(set(cards)), 2)
            self.assertEqual(set(answers), {'AnnounceCast', 'Pass'})
