"""Choose printed profiles for both seats before building their mana bases."""
from .tactical_card_roles import LANDS, creature_names, mana_sources, named_card

MATCHUPS = ('open', 'larger_blocker', 'trade', 'flying_vs_reach', 'flying_over_ground',
            'double_block', 'keyword')
_ATTACK = dict(min_power=1, exclude=('defender',))
_GROUND = ('defender', 'flying', 'menace', 'deathtouch', 'double strike', 'first strike')
_KEYWORDS = ('flying', 'reach', 'menace', 'first strike', 'double strike', 'trample',
             'deathtouch', 'lifelink', 'vigilance', 'indestructible', 'haste', 'defender')


def sample_combatants(rng, focus, purpose, *, matchup=None, controlled_race=False):
    from .tactical_setup import SetupRejected
    def draw(**role):
        candidates = [n for n in creature_names(**role) if n not in picked]
        if not candidates:
            raise SetupRejected('No unused Standard creature matches the proposed combat role')
        name = rng.choice(candidates)
        picked.add(name)
        return name

    picked = set()
    proposal = rng.choice(('open', 'open', *MATCHUPS))
    matchup = matchup or proposal
    if matchup not in MATCHUPS:
        raise ValueError(f'Unknown combat matchup {matchup}')
    n_attack, n_block = (rng.randint(1, 3) for _ in range(2))
    attack, block = [], []
    if controlled_race:
        # Proposal geometry puts pressure on a small blocker or a defender
        # facing several attackers. Native counterfactuals establish the flip.
        small = dict(min_power=1, max_power=2, max_toughness=3,
                     exclude=(*_GROUND, 'lifelink', 'indestructible'))
        large = dict(min_power=3, min_toughness=3, exclude=(*_GROUND, 'lifelink'))
        if purpose == 'blockers':
            attack = [draw(**large) for _ in range(rng.choice((1, 1, 2)))]
            block = [draw(**small) for _ in range(rng.choice((1, 1, 2)))]
        else:
            attack = [draw(**small) for _ in range(rng.choice((2, 2, 3)))]
            block = [draw(**large) for _ in range(rng.choice((1, 1, 2)))]
        matchup = 'race'
    else:
        if matchup in ('larger_blocker', 'trade'):
            attack.append(draw(min_power=1, max_power=4, max_toughness=4, exclude=_GROUND))
            card = named_card(attack[0])
            if matchup == 'larger_blocker':
                block.append(draw(min_power=card.toughness, min_toughness=card.power + 1))
            else:
                block.append(draw(min_power=card.toughness, max_toughness=card.power, exclude=_GROUND))
        elif matchup in ('flying_vs_reach', 'flying_over_ground'):
            attack.append(draw(require=('flying',), **_ATTACK))
            if matchup == 'flying_vs_reach':
                block.append(draw(require=('reach',), exclude=('flying',)))
        elif matchup == 'double_block':
            attack.append(draw(min_power=3, min_toughness=3, max_toughness=8, exclude=_GROUND))
            toughness = named_card(attack[0]).toughness
            block = [draw(min_power=(toughness + 1) // 2, max_power=toughness - 1, exclude=_GROUND)
                     for _ in range(2)]
        elif matchup == 'keyword':
            ability = rng.choice([kw for kw in _KEYWORDS if creature_names(require=(kw,))])
            side = block if ability in ('reach', 'defender') else attack
            side.append(draw(require=(ability,), min_power=int(side is attack)))
        while len(attack) < n_attack:
            attack.append(draw(**_ATTACK))
        while len(block) < n_block:
            block.append(draw(exclude=('flying', 'reach') if matchup == 'flying_over_ground' else ()))
    hands = [attack, block] if focus == 0 else [block, attack]
    palettes = [mana_sources(hand, fallback=rng.choice(LANDS)) for hand in hands]
    return hands, palettes, matchup
