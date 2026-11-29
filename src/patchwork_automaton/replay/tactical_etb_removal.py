"""Cast or hold a permanent whose entry or first Saga chapter can remove another permanent."""
from collections import Counter
from functools import lru_cache
import random
import re

from .tactical_card_roles import LANDS, MANA, mana_sources, named_card
from .tactical_etb_roles import AWAKEN, etb_removal_roles
from .tactical_setup import (
    AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, setup_choice,
)
from .tactical_spell_roles import spell_bodies
from .tactical_spells import _choose, _moves, _score, board, solve_spell
from .tactical_standard_pool import standard_role_cards


@lru_cache(maxsize=1)
def _props():
    # These permanents add target types without adding unrelated activated
    # abilities to the search. RustMage still resolves their static abilities.
    result = []
    for card in standard_role_cards():
        types = set(card.type_line.partition(' — ')[0].split())
        text = card.oracle_text.lower()
        if types & {'Artifact', 'Enchantment'} and card.ordinary_cost and card.mana_value <= 4:
            if ('Creature' not in types and 'Aura' not in card.type_line and 'Saga' not in card.type_line
                    and 'enters' not in text and ':' not in text and 'whenever' not in text
                    and 'at the beginning' not in text and 'as an additional cost' not in text):
                result.append(card)
    return tuple(result)


@lru_cache(maxsize=1)
def _nonbasic_lands():
    return tuple(c for c in standard_role_cards() if 'Land' in c.type_line and 'Basic' not in c.type_line
                 and re.fullmatch(r'(?:This land enters tapped\.\n)?\{T\}: Add \{[WUBRGC]\}(?: or \{[WUBRGC]\})?\.',
                                  c.oracle_text))


def _matches(role, card):
    types = set(card.type_line.partition(' — ')[0].lower().split())
    target = role.target
    if target == 'nonbasic_land':
        fits = 'land' in types and 'basic' not in types
    elif target == 'noncreature_artifact':
        fits = 'artifact' in types and 'creature' not in types
    elif target == 'noncreature_permanent':
        fits = 'creature' not in types
    elif target == 'nonland':
        fits = 'land' not in types
    elif target == 'permanent':
        fits = True
    else:
        fits = bool(types.intersection(target.replace('_or_', '_').split('_')))
    return (fits and (role.min_mana is None or card.mana_value >= role.min_mana)
            and (role.max_mana is None or card.mana_value <= role.max_mana)
            and (role.max_power is None or (card.power is not None and card.power <= role.max_power))
            and (role.max_toughness is None or (card.toughness is not None and card.toughness <= role.max_toughness))
            and (not role.excluded_subtype or role.excluded_subtype not in card.type_line.lower().split()))


@lru_cache(maxsize=None)
def _targets(role):
    pool = list(spell_bodies(max_cost=5, single_hit=True)) + list(_props())
    if role.target == 'nonbasic_land':
        pool.extend(_nonbasic_lands())
    return tuple(c for c in pool if _matches(role, c))


@lru_cache(maxsize=1)
def _blocker_pairs():
    # A target of the wrong type can still be a lethal attacker. Ask the
    # engine whether casting for the defender's body saves the player.
    pairs = []
    attackers = [c for c in spell_bodies(min_power=3, max_cost=4, single_hit=True)
                 if 'flying' not in c.combat_keywords and 'trample' not in c.combat_keywords]
    for role in etb_removal_roles():
        if ('Creature' in role.card.type_line.partition(' — ')[0].split()
                and role.card.toughness is not None and role.card.toughness > 0):
            mismatches = tuple(c for c in attackers if not _matches(role, c))
            if mismatches:
                pairs.append((role, mismatches))
    return tuple(pairs)


@lru_cache(maxsize=1)
def _ineligible_pairs():
    nonlands = spell_bodies(max_cost=4, single_hit=True) + _props()
    pairs = []
    for role in etb_removal_roles():
        ineligible = tuple(c for c in nonlands if c.name != role.card.name and not _matches(role, c))
        if ineligible:
            pairs.append((role, ineligible))
    return tuple(pairs)


def generate_etb_removal(runtime, seed, *, source_name=None, structure=None):
    """Build a random position, optionally fixing a source or public board type."""
    rng = random.Random(seed)
    learner = rng.randrange(2)
    enemy = 1 - learner
    actor = f'P{learner}'
    roles = etb_removal_roles(runtime)
    scenes = ('lands_only', 'friendly_only', 'opposing_victim', 'opposing_victim',
              'competing_targets', 'mixed_board', 'lethal_attacker', 'ineligible_permanent')
    if structure is not None and structure not in scenes:
        raise ValueError(f'Unknown entry-removal structure {structure}')
    if source_name is not None and not any(r.card.name == source_name for r in roles):
        raise ValueError(f'No entry-removal role for {source_name}')
    scene = structure or rng.choice(scenes)
    deployed = [[], []]
    if scene in ('lethal_attacker', 'ineligible_permanent'):
        pairs = _blocker_pairs() if scene == 'lethal_attacker' else _ineligible_pairs()
        if source_name is not None:
            pairs = [pair for pair in pairs if pair[0].card.name == source_name]
        if not pairs:
            raise SetupRejected(f'No matching board fixture for {source_name} in {scene}')
        role, candidates = rng.choice(pairs)
        deployed[enemy].append(rng.choice(candidates).name)
    else:
        if source_name is None and rng.randrange(5) == 0:
            source_name = AWAKEN
        role = next(r for r in roles if r.card.name == source_name) if source_name else rng.choice(roles)
        pool = [c for c in _targets(role) if c.name != role.card.name]
        if not pool and scene != 'lands_only':
            raise SetupRejected('No supported permanent matching this proposed target restriction')
        if scene in ('friendly_only', 'mixed_board'):
            deployed[learner].append(rng.choice(pool).name)
        if scene in ('opposing_victim', 'competing_targets', 'mixed_board'):
            count = 2 if scene == 'competing_targets' else 1
            if len(pool) < count:
                raise SetupRejected('Not enough distinct targets for this board')
            deployed[enemy].extend(c.name for c in rng.sample(pool, count))

    source = role.card
    hands = [list(names) for names in deployed]
    hands[learner].append(source.name)
    palettes = [mana_sources(hand, fallback=rng.choice(LANDS)) for hand in hands]
    for palette in palettes:
        if len(palette) < 3 and rng.randrange(3) == 0:
            palette.append(rng.choice([land for land in LANDS if land not in palette]))
    start = rng.choice(('P0', 'P1'))
    engine_seed = rng.getrandbits(64)
    setup = Setup(engine_seed, start, opening_decks(runtime, engine_seed, start, hands, palettes), [],
                  dict(family='etb_removal', source=source.name, roles=hands, structure=scene,
                       entry_kind=role.kind, effect=role.effect))
    root_step = 'Main2' if scene == 'lethal_attacker' else rng.choice(('Main1', 'Main2'))
    min_lands = source.mana_value + rng.randrange(3)
    pips = Counter(MANA[p] for p in re.findall(r'\{([WUBRG])\}', source.mana_cost))
    with open_game(runtime, setup) as (game, raw):
        for _ in range(1200):
            if raw['outcome']:
                break
            menu = raw['actions']
            objs = {o['id']:o for o in raw['objects']}
            field = [o for o in objs.values() if o['zone'] == 'Battlefield']
            seat = int(raw['actor'][1])
            move = None
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'priority' and raw['actor'] == raw['active'] and not raw['stack']:
                if raw['step'] in ('Main1', 'Main2'):
                    lands = [o for o in field if o['controller'] == raw['actor'] and o['name'] in BASIC_LANDS]
                    plays = [a for a in menu if a['kind'] == 'PlayLand']
                    if plays:
                        # Deploy a nonbasic target before cycling through the mana palette.
                        move = min(plays, key=lambda a: (objs[a['card']]['name'] not in deployed[seat],
                                                        sum(o['name']==objs[a['card']]['name'] for o in lands)))
                    casts = [a for a in menu if a['kind'] == 'AnnounceCast']
                    untapped = Counter(o['name'] for o in lands if not o['tapped'])
                    if move is None:
                        for action in casts:
                            name = objs[action['card']]['name']
                            if name in deployed[seat]:
                                body = named_card(name)
                                need = Counter(MANA[p] for p in re.findall(r'\{([WUBRG])\}', body.mana_cost))
                                if sum(untapped.values()) >= body.mana_value and not (need - untapped):
                                    move = action
                                    break
                    if move is None and seat == learner and raw['step'] == root_step:
                        ready = all(set(wanted) <= {o['name'] for o in field if o['controller'] == f'P{i}'}
                                    for i,wanted in enumerate(deployed))
                        power = sum(o['power'] for o in board(raw, f'P{enemy}'))
                        in_danger = raw['players'][learner]['life'] <= power
                        if (ready and sum(untapped.values()) >= min_lands and not (pips - untapped)
                                and any(objs[a['card']]['name']==source.name for a in casts)
                                and (scene != 'lethal_attacker' or in_danger)):
                            return setup
            elif raw['decision'] == 'attackers' and seat == enemy:
                if scene == 'lethal_attacker' or role.tapped:
                    life = raw['players'][learner]['life']
                    declared = sum(objs[a['card']]['power'] for a in raw['attack_declarations'])
                    move = next((a for a in menu if a['kind']=='Attack' and
                                 0 < objs[a['card']]['power'] < life - declared), None)
            move = move or _choose(menu, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass')
            move = move or setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported entry-removal setup prompt {raw["decision"]}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
    raise SetupRejected('Could not reach the proposed entry-removal window')


def solve_etb_removal(game, raw, *, max_nodes=6000, select_action=None):
    actor = raw['actor']
    enemy = 'P1' if actor == 'P0' else 'P0'
    if (raw['decision'] != 'priority' or raw['active'] != actor or raw['step'] not in ('Main1', 'Main2')
            or raw['stack'] or raw.get('waiting_triggers') or raw.get('resolving')):
        return dict(status='ungraded', reason='expected an empty main-phase cast window', nodes=0)
    castable_ids = {a['card'] for a in raw['actions'] if a['kind']=='AnnounceCast'}
    names = {r.card.name for r in etb_removal_roles()}
    sources = [o['id'] for o in raw['objects'] if o['id'] in castable_ids and o['zone']=='Hand' and o['name'] in names]
    if len(sources) != 1:
        return dict(status='ungraded', reason='expected one available entry-removal spell', nodes=0)
    if any(o['zone']=='Hand' and o['name'] not in BASIC_LANDS for o in game.observe(enemy)['objects']):
        return dict(status='ungraded', reason='opponent has an unknown nonland spell', nodes=0)
    danger = raw['players'][int(actor[1])]['life'] <= sum(o['power'] for o in board(raw,enemy))
    defend = raw['step']=='Main2' and danger
    end_turn = raw['turn'] + int(defend)
    end_step = 'Main2' if defend else ('BeginCombat' if raw['step']=='Main1' else 'End')

    def stop(view):
        return view['turn'] == end_turn and view['step'] == end_step and not (
            view['stack'] or view.get('waiting_triggers') or view.get('resolving'))

    def score(view, player):
        terminal, cards, life, _ = _score(view, player)
        if view['outcome']:
            return terminal, 0, 0, 0, 0
        material = -sum(o['power'] + o['toughness'] for o in board(view, enemy))
        # In these closed setups the held spell is the only nonland left in
        # hand. Keeping a card for later breaks a tie on board and card value.
        # Native hand counts are public even when the opponent acts at a leaf.
        hand = view['players'][int(actor[1])]['hand_count']
        return terminal, cards, material, hand, life

    return solve_spell(game, raw, max_nodes=max_nodes, select_action=select_action,
                       extra_action_kinds={'ChooseEffect', 'Discard', 'FinishQueue', 'PutTrigger'},
                       stop=stop, score=score, objective=(
                           'Through the opposing combat' if defend else 'Through resolution in this main phase') +
                       ': survive or win; maximize card advantage, minimize opposing creature material, '
                       'preserve cards in hand, then maximize life.')
