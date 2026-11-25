"""Bounded progress signals for the Hartford engine and tempo registrations."""
from collections import defaultdict

from .reward_combat import combat_damage

ENGINE_DECKS = frozenset({'bant-airbending', 'dimir-midrange', 'izzet-spellementals',
                          'jeskai-artifacts', 'jund-sacrifice'})

DOC = 'Doc Aurlock, Grizzled Genius'
APPA = 'Appa, Steadfast Guardian'
AANG = 'Aang, Swift Savior'
ASCENSION = 'Airbender Ascension'
PARTNERS = {AANG, ASCENSION}
ELEMENTALS = {'Eddymurk Crab', 'Hearth Elemental'}
SPECIALIST = 'Biotech Specialist'
BAGGINSES = 'The Sackville-Bagginses'
CURIOSITY = 'Enduring Curiosity'
CONSTRUCT = '@token/construct_artifact_scaling'
# Only these unrestricted sources from the two registrations are used for a
# mana witness. For conditional lands the engine menu supplies the colors.
MANA_LANDS = {'Island', 'Forest', 'Plains', 'Mountain', 'Breeding Pool',
              'Hallowed Fountain', 'Temple Garden', 'Floodfarm Verge', 'Hushwood Verge',
              'Riverpyre Verge', 'Spirebluff Canal', 'Steam Vents', 'Multiversal Passage',
              'Swamp', 'Blazemire Verge', 'Blood Crypt', 'Blooming Marsh', 'Overgrown Tomb',
              'Stomping Ground', 'Thornspire Verge'}
BASICS = ('Plains', 'Island', 'Swamp', 'Mountain', 'Forest', 'Wastes')


def _board(raw):
    return [o for o in raw['objects'] if o['zone'] == 'Battlefield' and not o.get('phased_out')]


def _printed(obj):
    return (obj.get('abilities') or {}).get('printed', True)


def _own(raw, board):
    return [o for o in board if o['controller'] == raw['viewer']]


def _unrestricted_sources(raw, board):
    """Return pooled mana and one set of possible one-mana colors per source."""
    seat = raw['viewer']
    pool = list(raw['players'][int(seat[1])]['mana'])
    for lot in raw.get('mana_lots', ()):
        if lot['player'] == seat and lot['restriction'] != 'Unrestricted':
            pool = [max(0, p - n) for p, n in zip(pool, lot['amounts'], strict=True)]
    sources = {o['id']: o['name'] for o in _own(raw, board) if not o['tapped']
               and o['name'] in MANA_LANDS}
    choices = defaultdict(set)
    for a in raw['actions']:
        ident = a.get('card')
        name = sources.get(ident)
        if name is None:
            continue
        if a['kind'] == 'TapMana' and name in BASICS:
            choices[ident].add(BASICS.index(name))
        elif a['kind'] in {'TapGrantedMana', 'AnnounceMana', 'ActivateMana', 'AnnounceGrantedMana'}:
            output = a.get('production', ())
            if sum(output) == 1 and not any(a.get('payment') or ()):
                choices[ident].add(output.index(1))
    return pool, choices.values()


def _can_pay(raw, board, generic, pips):
    pool, choices = _unrestricted_sources(raw, board)
    if sum(pool) + len(choices) < generic + len(pips):
        return False
    # Check the colored pips without spending a dual land twice.
    needed = list(pips)
    for color in pips:
        if pool[color] > 0:
            needed.remove(color)
            pool[color] -= 1
    if not needed:
        return True
    if len(needed) == 1:
        return any(needed[0] in colors for colors in choices)
    left, right = needed
    return any(left in a and right in b for i, a in enumerate(choices)
               for j, b in enumerate(choices) if i != j)


def _sources(raw):
    """Own usable cast proposals, paired with the visible source object."""
    if raw['viewer'] != raw['actor'] or raw['decision'] != 'priority':
        return
    objects = {o['id']: o for o in raw['objects'] if o['owner'] == raw['viewer']
               and o['zone'] in {'Hand', 'Exile'}}
    for a in raw['actions']:
        if (a['kind'] in {'AnnounceCast', 'AnnounceExile', 'AnnounceAirbend'}
                and a.get('face', 'Normal') == 'Normal' and not a.get('flash_surcharge')):
            source = objects.get(a['card'])
            if source is not None:
                yield a['kind'], source


def _elementals(raw, board):
    if any(o['name'] in ELEMENTALS and o['kinds'] & 1 for o in _own(raw, board)):
        return 1.
    spells = sum(1 for o in raw['objects'] if o['zone'] == 'Graveyard'
                 and o['owner'] == raw['viewer'] and o['kinds'] & 12)
    for _, card in _sources(raw):
        if card['name'] in ELEMENTALS:
            pips = (1, 1) if card['name'] == 'Eddymurk Crab' else (3,)
            if _can_pay(raw, board, max(0, 5 - spells), pips):
                return .5
    return 0.


def _bant(raw, board):
    live = {o['name'] for o in _own(raw, board) if _printed(o)}
    allowed_exile = {p['object']['card']: p['object'] for p in raw.get('exile_permissions', ())
                     if p['player'] == raw['viewer'] and p.get('airbend')}
    accessible = live | {o['name'] for o in raw['objects'] if o['owner'] == raw['viewer'] and
                         (o['zone'] == 'Hand' or (o['zone'] == 'Exile'
                          and allowed_exile.get(o['id']) == o['reference']))}
    pieces = sum((DOC in accessible, APPA in accessible, bool(PARTNERS & accessible)))
    blocked = any(o['name'] == 'Torpor Orb' and _printed(o) for o in board)
    if DOC in live and not blocked:
        for kind, source in _sources(raw):
            name = source['name']
            if ((name in PARTNERS and APPA in live) or (name == APPA and PARTNERS & live)):
                generic, pips = {APPA: (2, (0, 0)), AANG: (1, (0, 1)),
                                 ASCENSION: (1, (0,))}[name]
                if kind == 'AnnounceAirbend' or _can_pay(raw, board, generic, pips):
                    return .8
    return .15 * pieces


def _token_type(obj, subtype):
    return subtype in (obj.get('token') or {}).get('subtypes', '').split()


def _jeskai(raw, board):
    own = _own(raw, board)
    synth = any(o['name'] == 'Simulacrum Synthesizer' and _printed(o) for o in own)
    construct = any((o.get('token') or {}).get('factory_identity') == CONSTRUCT for o in own)
    if not (synth or construct):
        return 0.
    seat = int(raw['viewer'][1])
    safe = combat_damage(raw, f'P{1-seat}') < raw['players'][seat]['life']
    return (.4 * synth + .6 * construct) if safe else 0.


def _jund(raw, board):
    own = _own(raw, board)
    names = [o['name'] for o in own if _printed(o)]
    artifact_damage = 2 * names.count(SPECIALIST)
    token_damage = names.count(BAGGINSES)
    enemy = raw['players'][1 - int(raw['viewer'][1])]
    damage = 0
    if not enemy.get('hexproof_until_end_turn') and (artifact_damage or token_damage):
        # The Zealot consumes other creatures/artifacts for free. Without it,
        # Treasures fund themselves, and each Clue/Lander needs two mana.
        outlet = 'Umbral Collar Zealot' in names
        treasures = paid_tokens = 0
        for o in own:
            if not o.get('token'):
                continue
            artifact = bool(o['kinds'] & 16)
            if outlet and o['kinds'] & 17:
                damage += token_damage + artifact_damage * artifact
                continue
            may_tap = not o['tapped'] and (not o['kinds'] & 1 or not o['summoning_sick'])
            if _printed(o):
                if _token_type(o, 'Treasure') and may_tap:
                    treasures += 1
                elif _token_type(o, 'Clue') or (_token_type(o, 'Lander') and may_tap):
                    paid_tokens += 1
        if not outlet:
            sacrifices = treasures
            if paid_tokens:
                pool, lands = _unrestricted_sources(raw, board)
                sacrifices += min(paid_tokens, (sum(pool) + len(lands) + treasures) // 2)
            damage += sacrifices * (artifact_damage + token_damage)
    # A paid sacrifice can remain on the stack after the payoff permanent
    # leaves play. Its source no longer needs to be on the battlefield.
    if not enemy.get('hexproof_until_end_turn'):
        for packet in raw['stack']:
            if _trigger(packet, raw['viewer'], SPECIALIST, 1):
                damage += 2
            elif _trigger(packet, raw['viewer'], BAGGINSES, 1):
                damage += 1
    return min(1., max(0., (20 - enemy['life'] + damage) / 20))


def engines_potential(deck_id, raw):
    """Instantaneous potential. Use EngineRewardTracker to include resolved milestones."""
    if deck_id == 'dimir-midrange':
        return 0.
    return _POTENTIALS[deck_id](raw, _board(raw))


_POTENTIALS = {'bant-airbending': _bant, 'izzet-spellementals': _elementals,
               'jund-sacrifice': _jund, 'jeskai-artifacts': _jeskai}
_DAMAGE_STEPS = {'FirstStrikeDamage', 'CombatDamage', 'EndCombat'}


def _trigger(packet, seat, name, index):
    source = packet.get('source') or {}
    return (source.get('card') == name and packet['controller'] == seat
            and packet['kind'] == {'TriggeredAbility': {'ability': index}})


class EngineRewardTracker:
    """Small per-game, per-seat memory for the first witnessed payoff events."""

    def __init__(self, deck_id):
        if deck_id not in ENGINE_DECKS:
            raise ValueError(f'Unknown engine reward deck {deck_id!r}')
        self.deck_id = deck_id
        self.seat = None
        self.revision = None
        self.pending = None
        self.paid_combat = False
        self.combats = 0
        self.milestone = 0.
        self.potential = 0.

    def observe(self, raw):
        seat, revision = raw['viewer'], raw['revision']
        if self.seat is not None and (seat != self.seat or revision < self.revision):
            raise ValueError('Engine reward tracker reused across seats or rewound')
        if revision == self.revision:
            return self.potential
        if self.revision is not None and revision != self.revision + 1:
            self.pending = None
        self.seat, self.revision = seat, revision
        if self.deck_id == 'dimir-midrange':
            self.potential = self._dimir(raw)
        elif self.deck_id == 'bant-airbending':
            self.potential = self._airbending(raw)
        elif self.deck_id == 'izzet-spellementals':
            if self.milestone < 1.:
                self.milestone = max(self.milestone, engines_potential(self.deck_id, raw))
            self.potential = self.milestone
        else:
            self.potential = engines_potential(self.deck_id, raw)
        return self.potential

    def _dimir(self, raw):
        stack = raw['stack']
        turn = raw['turn']
        drawn = raw['players'][int(self.seat[1])]['cards_drawn_this_turn']
        if raw['step'] not in _DAMAGE_STEPS:
            self.paid_combat = False
        if self.pending:
            stack_id, previous_drawn, trigger_turn = self.pending
            if (not self.paid_combat and turn == trigger_turn and drawn > previous_drawn
                    and not any(p['id'] == stack_id for p in stack)):
                self.combats += 1
                self.paid_combat = True
        self.pending = None
        if (stack and not self.paid_combat and raw['step'] in _DAMAGE_STEPS
                and _trigger(stack[-1], self.seat, CURIOSITY, 0)):
            self.pending = (stack[-1]['id'], drawn, turn)
        # Each productive combat gives diminishing feedback, at most once in that combat.
        return self.combats / (1 + self.combats)

    def _airbending(self, raw):
        if self.milestone:
            return 1.
        stack = raw['stack']
        board = _board(raw)
        allies = sum(_token_type(o, 'Ally') for o in _own(raw, board))
        if self.pending:
            stack_id, before = self.pending
            if allies > before and not any(p['id'] == stack_id for p in stack):
                self.milestone = 1.
                return 1.
        self.pending = None
        # The Appa trigger must be responding to a free airbent Aang/Ascension,
        # distinguishable from Appa making an Ally from an unrelated exiled card.
        if (len(stack) >= 2 and _trigger(stack[-1], self.seat, APPA, 1)
                and any(o['name'] == DOC and _printed(o) for o in _own(raw, board))
                and not any(o['name'] == 'Torpor Orb' and _printed(o) for o in board)):
            spell = stack[-2]
            cast = spell.get('cast') or {}
            name = (spell.get('source') or {}).get('card', '').split(' // ')[0]
            if (spell['kind'] == 'Spell' and spell['controller'] == self.seat and name in PARTNERS
                    and cast.get('method') == 'Airbend' and not any(cast['payment'])):
                self.pending = (stack[-1]['id'], allies)
        return _bant(raw, board)
