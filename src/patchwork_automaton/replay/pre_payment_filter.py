"""Sufficient proofs of inability to pay for selected Hartford priority proposals.

The supply envelope follows the frozen Hartford locked-payment audit. At
priority the cost is not locked, so only independently identified fixed printed
routes on reviewed boards qualify. Returning an action is an abstention or a
passed necessary condition, never a promise that every cost can be paid.
"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re


COLORS = 'WUBRGC'
CATALOGUE = 'b56ca2fdc323813eb5751bcd116a3fbbddbf20e7a97c224f24e354b88da9fc4a'

# Minimum payment of the normal hand cast. Kicker and optional costs can
# increase it. These names have no intrinsic reducer, alternative payment, X
# or hybrid choice on this route in RustMage 6aa09c34c.
SPELLS = frozenset({
    'Hill Giant', 'Savannah Lions', 'Shock', 'Murder', 'Opt', 'Stock Up', 'Duress',
    'Sleight of Hand', 'Spell Pierce', 'Spell Snare', 'Shoot the Sheriff', 'Burst Lightning',
    'Llanowar Elves', 'Mossborn Hydra', 'Spyglass Siren', 'Hinterland Sanctifier',
    'Greedy Freebooter', 'Balmor, Battlemage Captain', 'Essence Channeler',
    'Amalia Benavides Aguirre', 'Keen-Eyed Curator', 'Lunar Convocation', 'Repurposing Bay',
    'Simulacrum Synthesizer', 'Torpor Orb', 'The Mind Stone', 'Slickshot Show-Off',
    'Enduring Curiosity', 'Marauding Mako', "Tishana's Tidebinder", 'Floodpits Drowner',
    'Jeskai Revelation', 'Deadly Cover-Up', 'United Battlefront', 'Ancestral Anger',
    'Firebending Lesson', 'Drake Hatcher', 'Bloodghast', 'Pest Control', 'Bitter Triumph',
    'Get Out', 'Turn Inside Out',
})

# A fetch or filter is treated generously. Grant conditional colors and
# restricted mana unconditionally. Each physical source contributes its
# highest one-activation output once to the total, even if it offers several
# productions. The source table is from the Hartford payment-bound audit.
SOURCE_GROUPS = {
    'W': 'Plains|The Mind Stone', 'U': 'Island', 'B': 'Swamp|Great Arashin City',
    'R': 'Mountain', 'G': 'Forest|Bramble Familiar|Llanowar Elves|Ba Sing Se',
    'C': 'Wastes|Demolition Field|Fomori Vault|Soulstone Sanctuary',
    'WU': 'Deserted Beach|Floodfarm Verge|Hallowed Fountain|Meticulous Archive',
    'WB': 'Bleachbone Verge|Concealed Courtyard|Godless Shrine|Shattered Sanctum',
    'WR': 'Inspiring Vantage|Sacred Foundry|Sundown Pass',
    'WG': 'Hushwood Verge|Temple Garden', 'UB': 'Gloomlake Verge|Watery Grave|Restless Reef|Undercity Sewers',
    'UR': 'Riverpyre Verge|Steam Vents|Spirebluff Canal', 'UG': 'Breeding Pool',
    'BR': 'Blazemire Verge|Blood Crypt', 'BG': 'Blooming Marsh|Overgrown Tomb',
    'RG': 'Stomping Ground|Thornspire Verge', 'UBC': 'Hidden Lair',
    'WUBRGC': 'Starting Town|Great Hall of the Biblioplex|Castle Doom|Cavern of Souls|Multiversal Passage',
    'WUBRG': 'Gene Pollinator',
}
SUPPLY = {name: (colors, 1) for colors, group in SOURCE_GROUPS.items() for name in group.split('|')}
SUPPLY.update({'Tablet of Discovery': ('R', 2), 'Interdimensional Web Watch': ('WUBRG', 2),
               'The Enigma Jewel': ('C', 2)})
# Reviewed permanents that neither modify costs nor permit an untap, mana
# generation or a free cast during a payment. Linked-return permanents,
# tokens, transforming permanents with active back faces, and other unknown
# providers cause abstention. Fetch abilities cannot resolve during payment.
NEUTRAL = {
    'Hill Giant', 'Savannah Lions', 'Mossborn Hydra', 'Hinterland Sanctifier',
    'Spyglass Siren', 'Greedy Freebooter', 'Keen-Eyed Curator', 'Lunar Convocation',
    'Repurposing Bay', 'Bloodghast', 'Marauding Mako', 'Balmor, Battlemage Captain',
    'Drake Hatcher', 'Torpor Orb', 'Slickshot Show-Off', 'Essence Channeler',
    'Amalia Benavides Aguirre', 'Fabled Passage', 'Escape Tunnel', 'Elven Passage',
}
DYNAMIC = ('animations', 'borrowed_abilities', 'temporary_abilities', 'temporary_controls',
           'delayed_main_mana', 'keyword_effects', 'exile_links', 'linked_free_cast_approvals',
           'resolution_free_casts', 'spell_characteristics', 'paradigms', 'preparations')
FIXTURE_CARDS = {'Hill Giant', 'Savannah Lions', 'Shock', 'Murder', 'Wastes'}


@lru_cache(maxsize=1)
def deck_names():
    """A priority hand can itself contain a mana ability. Scope the audit."""
    root = os.environ.get('RUSTMAGE_ROOT')
    if not root:
        return frozenset()
    path = Path(root) / 'data/decks/hartford-standard.json'
    if not path.is_file():
        return frozenset()
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != '49b5286cc2e30d78a1be1d95fd2662c489858c474d03f9132511954d09dc3156':
        return frozenset()
    archive = json.loads(content)
    return frozenset(r['name'].split(' // ')[0] for deck in archive['decks'].values()
                     for r in deck['mainboard']) | FIXTURE_CARDS


@lru_cache(maxsize=1)
def native_costs():
    root = Path(os.environ.get('RUSTMAGE_ROOT', '.'))
    catalogue_path = root / 'data/catalogue-identities.json'
    if not catalogue_path.is_file():
        return {}, {}
    manifest = catalogue_path.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != '7e1feba52a8579f039ae1f129c3f8b590d8d922a989b3c44b19ad7aeae671a05':
        return {}, {}
    catalog = json.loads(manifest)
    aliases = dict(catalog['aliases'])
    spells = {}
    for name in SPELLS:
        card = catalog['cards'][aliases[name]]
        if card['name'] != name or not re.fullmatch(r'(?:\{(?:\d+|[WUBRGC])\})+', card['mana_cost']):
            continue
        colored = tuple(card['colored'])
        spells[name] = (card['generic'] + sum(colored), colored)
    # This catalogue has no activated ability prices. These seven reviewed
    # slots are extracted from its companion typed Rust sources at build time.
    extraction = Path(__file__).with_name('pre_payment_ability_costs.json').read_bytes()
    if hashlib.sha256(extraction).hexdigest() != '456248cb22b44923f52e2e71d1da5b519784a1b5152aced02d6f8a9ab6b20b47':
        raise ValueError('Unexpected RustMage activation price export')
    abilities = {}
    for row in json.loads(extraction)['rows']:
        pips = tuple(row['colored'])
        abilities[(row['name'], row['slot'])] = ((row['generic'] + sum(pips), pips), row['tap'])
    return spells, abilities


def board_budget(raw, objects):
    if any(raw.get(k) for k in DYNAMIC):
        return None
    actor = raw['actor']
    player = raw['players'][int(actor[1])]
    # These turn-long effects can outlive their source. They change this
    # player's cost or mana output without changing the visible permanents.
    if any(player.get(k) for k in ('turn_cast_grants', 'colored_spell_reductions', 'mountain_mana_bonus')):
        return None
    pool = player['mana']
    if len(pool) != 6:
        return None
    lots = [0] * 6
    for lot in raw.get('mana_lots', ()):
        if lot['player'] == actor:
            for i, n in enumerate(lot['amounts']):
                lots[i] += n
    # Some lots carry use restrictions. Granting all of them can only increase supply.
    available = [max(n, lots[i]) for i, n in enumerate(pool)]
    available[3] += player.get('combat_red_mana', 0)
    total = sum(available)
    sources = {}
    for ident, obj in objects.items():
        zone = obj['zone']
        name = (obj.get('card') or '').split(' // ')[0]
        if zone == 'Hand' and obj['controller'] == actor and name not in deck_names():
            return None
        if zone not in ('Battlefield', 'Command'):
            continue
        subtypes = obj.get('granted_subtypes', {})
        if (zone == 'Command' or obj.get('token') or obj.get('attached_to') is not None
                or (obj.get('name') or '').split(' // ')[0] != name
                or any(subtypes.get(k) for k in ('suppress_printed','all_creature_types','chosen','added','creature_types'))
                or name not in SUPPLY and name not in NEUTRAL):
            return None
        if obj['controller'] != actor or obj['tapped'] or name not in SUPPLY:
            continue
        colors, amount = SUPPLY[name]
        sources[ident] = (colors, amount)
        total += amount
        for i, c in enumerate(COLORS):
            if c in colors:
                available[i] += amount
    # If the visible live menu has an out-of-scope grant or higher output,
    # preserve every candidate on the board. Never hide these mana options.
    for action in raw['actions']:
        kind = action['kind']
        if kind == 'TapGrantedMana':
            # Passage chooses one basic type and taps once for its mana. Only
            # the grant to its own exact incarnation is covered by this bound.
            obj = objects.get(action.get('card'), {})
            if obj.get('card') != 'Multiversal Passage' or action.get('grantor') != obj.get('reference'):
                return None
        elif kind not in ('TapMana','AnnounceMana','ActivateMana'):
            if 'Mana' in kind and (kind.startswith(('Tap','Activate','Announce'))):
                return None
            continue
        source = sources.get(action.get('card'))
        if source is None:
            return None
        colors, qty = source
        produced = action.get('production') or ()
        if sum(produced) > qty or any(n and c not in colors for n,c in zip(produced, COLORS)):
            return None
    return total, available, sources


class PrePaymentFilter:
    def __init__(self):
        self.report = dict(priority_menus=0, menus_filtered=0, unknown_boards=0,
                           offered=Counter(), supported=Counter(), removed=Counter(),
                           unknown=Counter(), reasons=Counter(), removed_cards=Counter())

    def _remove(self, raw, present=None):
        if (raw.get('decision') != 'priority' or raw.get('actor') != raw.get('viewer')
                or raw.get('attempt') or raw.get('schema') != 227 or raw.get('catalogue') != CATALOGUE):
            return set()
        self.report['priority_menus'] += 1
        proposals = [(i, action) for i, action in enumerate(raw['actions'])
                     if action['kind'] in ('AnnounceCast', 'AnnounceActivate')
                     and (present is None or i in present)]
        if not proposals:
            return set()
        objects = {obj['id']: obj for obj in raw['objects']}
        budget = board_budget(raw, objects)
        if budget is None:
            self.report['unknown_boards'] += 1
        removed = set()
        spells, abilities = native_costs()
        for index, action in proposals:
            kind = action['kind']
            family = 'spell' if kind == 'AnnounceCast' else 'ability'
            self.report['offered'][family] += 1
            ident = action.get('card')
            obj = objects.get(ident, {})
            name = (obj.get('card') or '').split(' // ')[0]
            if family == 'spell' and obj.get('zone') == 'Hand':
                cost, reserve = spells.get(name), False
            elif family == 'ability' and obj.get('zone') == 'Battlefield':
                cost, reserve = abilities.get((name, action.get('ability')), (None, False))
            else:
                cost, reserve = None, False
            if budget is None or cost is None or obj.get('controller') != raw['actor']:
                self.report['unknown'][family] += 1
                continue
            self.report['supported'][family] += 1
            total, available, sources = budget
            colors, qty = sources.get(ident, ('', 0)) if reserve else ('', 0)
            needed, pips = cost
            if needed > total - qty:
                reason = 'total_mana'
            elif any(n > available[i] - (qty if c in colors else 0) for i,(n,c) in enumerate(zip(pips, COLORS))):
                reason = 'colored_mana'
            else:
                continue
            removed.add(index)
            self.report['reasons'][reason] += 1
            self.report['removed'][family] += 1
            self.report['removed_cards'][f'{family}:{name}'] += 1
        if removed:
            self.report['menus_filtered'] += 1
        return removed

    def filter_actions(self, raw):
        removed = self._remove(raw)
        return [action for i,action in enumerate(raw['actions']) if i not in removed]

    def restrict(self, view):
        if view.decision is None or view.native.get('decision') != 'priority':
            return view
        present = {int(option.id.split(':')[1]) for option in view.decision.options
                   if option.kind == 'finite' and option.id.startswith('action:')}
        removed = self._remove(view.native, present)
        if not removed:
            return view
        options = tuple(option for option in view.decision.options if not (
            option.kind == 'finite' and option.id.startswith('action:')
            and int(option.id.split(':')[1]) in removed))
        decision = replace(view.decision, options=options)
        return view._replace(decision=decision) if hasattr(view, '_replace') else replace(view, decision=decision)
