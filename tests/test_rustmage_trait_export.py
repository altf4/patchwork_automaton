"""Regression cases for the modern RustMage trait export and packer gate."""
from pathlib import Path
import runpy
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
EXPORT = runpy.run_path(str(SCRIPTS / 'export-rustmage-card-traits.py'))
VALIDATE = runpy.run_path(str(SCRIPTS / 'refresh-hartford-traits.py'))['validate_cards']


def prepared(identity, alternative):
    colored = [int(c == alternative) for c in 'WUBRGC']
    card = dict(name='Seed Suture', identity=identity, provenance=dict(category='prepare'),
                flags=[], implemented=True, rules_known=True, unknown_nodes=0, known_nodes=2,
                kinds=4, colors=17, keywords=0, produced_colors=0, mana_cost='{G/W}', mana_value=1,
                cost=dict(generic=0, colored=[0]*6), combined_cost=False,
                alternative_costs=[dict(kind='hybrid_alternative', mana_value=1,
                                        cost=dict(colored=colored, generic=0))],
                numbers={}, x_symbols=0, power=None, toughness=None, starting_loyalty=None)
    card['features'] = EXPORT['vector'](card)
    return card


class TraitExportTests(unittest.TestCase):
    def test_hybrid_prepared_spells_ignore_payment_order(self):
        a, b = prepared('@prepare/a', 'G'), prepared('@prepare/b', 'W')
        self.assertEqual(a['features'], b['features'])
        aliases = {}
        self.assertEqual(EXPORT['add_face_aliases']([b, a], aliases), [])
        self.assertEqual(aliases, {'Seed Suture': '@prepare/a'})
        b['mana_value'] = 2
        aliases.clear()
        self.assertEqual(EXPORT['add_face_aliases']([a, b], aliases), ['Seed Suture'])
        self.assertFalse(aliases)

    def test_front_names_preserve_engine_faces_and_hidden_mask(self):
        card = dict(name='Front // Second', identity='Both', provenance=dict(category='physical'),
                    features=[1], mana_value=2)
        aliases = {'Front': 'Individual room'}
        EXPORT['add_face_aliases']([card], aliases)
        self.assertEqual(aliases['Front'], 'Individual room')
        hidden = dict(card, name='', identity='Face down', provenance=dict(category='face_down'))
        aliases.clear()
        EXPORT['add_face_aliases']([card, hidden], aliases)
        self.assertEqual(aliases, {'Front': 'Both'})

    def test_a_known_name_alone_does_not_pass_refresh(self):
        columns = ['metadata_known', 'implemented', 'rules_known', 'unknown_rules']
        cfg = dict(encoder=dict(base=dict(trait_features=columns)), aliases={'A': 'A // B'},
                   traits={}, mana_values={'A // B': 0})
        for row in (None, [1, 0, 0, 1], [1, 1, 0, 1]):
            if row is not None:
                cfg['traits']['A // B'] = row
            with self.assertRaisesRegex(ValueError, 'lack implemented rules'):
                VALIDATE(cfg, {'A'})
        cfg['traits']['A // B'] = [1, 1, 1, 1]
        VALIDATE(cfg, {'A'})
        cfg['mana_values'].clear()
        with self.assertRaisesRegex(ValueError, 'mana'):
            VALIDATE(cfg, {'A'})
