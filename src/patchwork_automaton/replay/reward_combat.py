"""Bounded Hartford aggro and control potentials from the seat's native view."""

from collections import defaultdict

from .card_vocabulary import KEYWORD_BITS


COMBAT_DECKS = frozenset({
    'izzet-prowess', 'mono-green-landfall', 'mardu-discard', 'bw-lifegain',
    'four-color-control',
})
_POSTCOMBAT = {'EndCombat', 'Main2', 'End', 'Cleanup'}
_SOURCES = {
    'Aunt May', 'Case of the Uneaten Feast', 'Haliya, Guided by Light',
    'Hinterland Sanctifier', 'Liliana the Faultless',
}
_PAYOFFS = {
    'Amalia Benavides Aguirre', 'Enlightened Confidant', 'Essence Channeler',
    'Haliya, Guided by Light', 'Lunar Convocation', "Moseo, Vein's New Dean",
    'Starscape Cleric',
}


def _has(obj, keyword):
    return bool(obj['keywords'] & (1 << KEYWORD_BITS[keyword]))


def _opponent(seat):
    return {'P0': 'P1', 'P1': 'P0'}[seat]


def _life(raw, seat):
    return raw['players'][int(seat[1])]['life']


def _untapped(obj, untap_before_combat):
    return not obj['tapped'] or (untap_before_combat and not obj['counters'].get('stun'))


def _can_block(blocker, attacker):
    if _has(attacker, "can't be blocked"):
        return False
    if _has(attacker, 'flying') and not (_has(blocker, 'flying') or _has(blocker, 'reach')):
        return False
    if _has(attacker, 'skulk') and blocker['power'] > attacker['power']:
        return False
    if (attacker['name'] in {'Elusive Otter', "Elusive Otter // Grove's Bounty"}
            and (attacker.get('abilities') or {}).get('printed', True)
            and blocker['power'] < attacker['power']):
        return False
    # Effective RustMage protection bits 32..36 use the same order as colors.
    return not ((attacker['keywords'] >> 32) & blocker.get('colors', 0) & 31)


def _strikes(attacker, normal_only):
    if normal_only:
        return int(_has(attacker, 'double strike') or not _has(attacker, 'first strike'))
    return 1 + int(_has(attacker, 'double strike'))


def _absorption(blocker, attacker, future):
    if _has(attacker, 'deathtouch'):
        return 1
    return max(0, blocker['toughness'] - (0 if future else blocker['damage']))


def _damage(attacker, blockers, was_blocked, future, normal_only):
    strikes = _strikes(attacker, normal_only)
    power = max(0, attacker['power'])
    if not (was_blocked or blockers):
        return power * strikes
    if not _has(attacker, 'trample'):
        return 0
    # Absorb each blocker's remaining toughness once; deathtouch needs one.
    # This is a public-board pressure estimate, not a damage-assignment solver.
    absorption = sum(_absorption(blocker, attacker, future) for blocker in blockers)
    return max(0, power * strikes - absorption)


def combat_damage(raw, attacker_seat, *, pressure_by_id=None):
    """Estimate player damage in this seat's next combat using only visible creatures.

    Assume existing creatures survive to the next untap and use current visible
    stats. Predict blocks greedily until declarations are committed. Ignore
    future spells, combat tricks, attack triggers and damage-prevention effects.
    Optional pressure caps select which connecting threats count after the
    defending player has allocated blockers against the entire attack.
    """
    defending = _opponent(attacker_seat)
    step = raw['step']
    active = raw['active'] == attacker_seat
    damage_done = step == 'CombatDamage' and raw['decision'] != 'damage'
    future = not active or step in _POSTCOMBAT or damage_done
    defenders_untap = future and active
    # After first strike damage only the regular step is still ahead.
    normal_only = not future and (step == 'CombatDamage' or (
        step == 'FirstStrikeDamage' and raw['decision'] != 'damage'))
    attacks_fixed = not future and (step in {'Blockers', 'FirstStrikeDamage', 'CombatDamage'}
                                    or (step == 'Attackers' and raw['decision'] != 'attackers'))
    blocks_fixed = attacks_fixed and step != 'Attackers' and raw['decision'] != 'blockers'

    creatures = {obj['id']: obj for obj in raw['objects']
                 if obj['zone'] == 'Battlefield' and not obj.get('phased_out')
                 and obj['kinds'] & 1 and obj['toughness'] > 0}
    declarations = {row['card']: row for row in raw.get('attack_declarations', ())}
    # The declaration menu knows extra card-specific restrictions, costs and
    # defender choices. It is complete only for the seat currently choosing.
    legal_attackers = legal_blocks = None
    if not future and raw['decision'] == 'attackers' and raw['viewer'] == attacker_seat:
        legal_attackers = {a['card'] for a in raw['actions'] if a['kind'] == 'Attack'}
        legal_attackers.update(key for key, row in declarations.items()
                               if row['defender'] == {'Player': defending})
    if not future and raw['decision'] == 'blockers' and raw['viewer'] == defending:
        legal_blocks = {(a['blocker'], a['attacker']) for a in raw['actions'] if a['kind'] == 'Block'}
    attackers = []
    available = []
    for obj in creatures.values():
        if obj['controller'] == defending:
            if (_untapped(obj, defenders_untap) and not _has(obj, "can't block")
                    and not _has(obj, 'decayed')):
                available.append(obj)
        elif legal_attackers is not None:
            if obj['id'] in legal_attackers:
                attackers.append(obj)
        elif attacks_fixed:
            declared = declarations.get(obj['id'])
            if declared is not None:
                if declared['defender'] == {'Player': defending}:
                    attackers.append(obj)
            elif obj['attacking']:
                attackers.append(obj)
        elif (_untapped(obj, future) and not _has(obj, 'defender')
              and (future or not obj['summoning_sick'] or _has(obj, 'haste'))):
            attackers.append(obj)

    assigned = defaultdict(list)
    used = set()
    if attacks_fixed:
        for blocker, attacker in raw.get('blocks', ()):
            if blocker in creatures:
                assigned[attacker].append(creatures[blocker])
                used.add(blocker)
    # Ordinary chump blocks prevent all damage. Secure those first, starting
    # with the biggest threat per required blocker, then absorb trample damage.
    def priority(a):
        required = 1 + int(_has(a, 'menace'))
        return (_has(a, 'trample'), -a['power'] * _strikes(a, normal_only) / required, a['id'])

    total = 0
    for attacker in sorted(attackers, key=priority):
        key = attacker['id']
        chosen = assigned[key]
        was_blocked = attacks_fixed and declarations.get(key, {}).get('blocked', False)
        if not blocks_fixed and (not (was_blocked or chosen) or _has(attacker, 'trample')):
            eligible = [b for b in available if b['id'] not in used
                        and ((b['id'], key) in legal_blocks if legal_blocks is not None
                             else _can_block(b, attacker))]
            trample = _has(attacker, 'trample')
            # Save flying/reach blockers for flyers where possible.
            eligible.sort(key=lambda b: (
                (_has(b, 'flying') or _has(b, 'reach')) and not _has(attacker, 'flying'),
                -b['toughness'] if trample else b['toughness'], b['id']))
            required = max(0, 1 + int(_has(attacker, 'menace')) - len(chosen))
            if len(eligible) >= required:
                remaining = _damage(attacker, chosen, was_blocked, future, normal_only)
                for blocker in eligible:
                    if not required and (not trample or remaining <= 0):
                        break
                    chosen.append(blocker)
                    used.add(blocker['id'])
                    required = max(0, required - 1)
                    remaining -= _absorption(blocker, attacker, future)
        connected = _damage(attacker, chosen, was_blocked, future, normal_only)
        if pressure_by_id is not None:
            connected = min(connected, pressure_by_id.get(key, 0))
        total += connected
    return total


def _discard_pressure(raw, board):
    growth = {}
    for obj in board:
        name = obj['name']
        if name == 'Marauding Mako':
            growth[obj['id']] = obj['counters'].get('plus_one', 0)
        elif name == 'Moonshadow':
            growth[obj['id']] = max(0, 6 - obj['counters'].get('minus_one', 0))
        elif name == 'Bloodghast':
            growth[obj['id']] = max(0, obj['power'])
    if not any(growth.values()):
        return 0
    return combat_damage(raw, raw['viewer'], pressure_by_id=growth)


def combat_potential(deck_id, raw):
    """Return the deck's normalized [0, 1] seat-relative progress score."""
    seat = raw['viewer']
    opponent = _opponent(seat)
    opposing_life = _life(raw, opponent)
    if deck_id == 'izzet-prowess':
        return min(1., max(0., (20 - opposing_life) / 20))
    if deck_id == 'mono-green-landfall':
        return min(1., combat_damage(raw, seat) / max(1, opposing_life))
    if deck_id == 'four-color-control':
        danger = min(1., combat_damage(raw, opponent) / max(1, _life(raw, seat)))
        return 1. - danger ** 2
    board = [obj for obj in raw['objects'] if obj['zone'] == 'Battlefield' and obj['controller'] == seat
             and not any(obj.get(flag) for flag in ('phased_out', 'face_down', 'faceDown', 'hideInfo'))]
    if deck_id == 'mardu-discard':
        return min(1., _discard_pressure(raw, board) / max(1, min(8, opposing_life)))
    if deck_id == 'bw-lifegain':
        sources = payoffs = False
        for obj in board:
            if (obj.get('abilities') or {}).get('printed', True):
                sources |= obj['name'] in _SOURCES
                payoffs |= obj['name'] in _PAYOFFS
        return 1. if sources and payoffs else .25 * (sources + payoffs)
    raise ValueError(f'Unknown combat reward deck {deck_id!r}')
