"""Build and replay tactical positions through the schema-227 RustMage action API."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import random

from ..backends.rustmage import load_binding
from .auto_payment import SpellPaymentController
from .runtime_227 import RUNTIME_SCHEMA
from .tactical_card_roles import LANDS
from .tactical_combat_roles import sample_combatants
from .tactical_standard_pool import standard_combat_pool, standard_pool_provenance

# The original generator used these cards. Its stored witnesses depend on
# the original search/cache behavior, including cards outside Standard.
LEGACY_COMBAT_CREATURES = frozenset((
    'Savannah Lions', "Bishop's Soldier", "Healer's Hawk", 'Leonin Skyhunter',
    'Brightblade Stoat', 'Shrike Force', 'Piranha Fly', 'Daring Thunder-Thief',
    'Highborn Vampire', 'Squirrelanoids', 'Hullcarver', 'Goblin Piker', 'Hill Giant',
    'Swab Goblin', 'Brazen Scourge', 'Skyraker Giant', 'Raging Redcap', 'Grizzly Bears',
    'Bear Cub', 'Jibbirik Omnivore', 'Ankle Biter', 'Ordinary Bear', 'Magnigoth Sentry',
    'Colossadactyl', 'Dragon Sniper', 'Thornweald Archer',
))
BASIC_LANDS = frozenset(LANDS)
COMBAT_CREATURES = LEGACY_COMBAT_CREATURES | {c.name for c in standard_combat_pool() if c.passive}
AUTO_PAY = {'kind': 'AutoPayMana'}


class SetupRejected(ValueError):
    """The proposed setup did not reach the requested legal decision."""


@dataclass
class Setup:
    engine_seed: int
    starting_player: str
    decks: list[list[str]]
    actions: list[dict]
    tags: dict

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, record):
        return cls(**record)


@lru_cache(maxsize=4)
def _binding(runtime):
    return load_binding(runtime, expected_schema=RUNTIME_SCHEMA)


def actor_view(game, raw):
    """Return only the current actor's native view, including a terminal result."""
    if raw.get('outcome') is not None or raw['viewer'] == raw['actor']:
        return raw
    return game.observe(raw['actor'])


def apply_action(game, raw, action):
    """Apply a replayable native action or the same auto-payment used in play."""
    if action == AUTO_PAY:
        result = game.auto_pay_mana(raw)
        status = result['auto_tap']['status']
        if status in ('paid', 'completed'):
            after = result['observation']
        elif status == 'needs_decision':
            # Some legal payments, including casts above another spell on the
            # stack, are declined by the native fast path. Use the same fallback
            # choice order as production. Keep non-mana decisions with the actor.
            controller = SpellPaymentController()
            controller.observe(raw)
            root = raw['attempt']['attempt_id']
            after = raw
            for _ in range(32 * (len(raw['objects']) + 1)):
                if after.get('last_attempt_outcome') and after['last_attempt_outcome'].get('attempt_id') == root:
                    if after['last_attempt_outcome']['outcome'] == 'failed':
                        raise SetupRejected('Native funding attempt failed')
                    if after['last_attempt_outcome']['outcome'] == 'completed':
                        break
                if not after.get('attempt') or after['actor'] != raw['actor']:
                    break
                step = controller._fallback(after, root)
                if step is None:
                    if after['revision'] == raw['revision']:
                        raise SetupRejected('Staged payment requires a strategic decision')
                    break
                current = game.act(after, step)
                controller.applied(after, step, current)
                after = current
            else:
                raise SetupRejected('Native fallback exceeded its funding budget')
        else:
            raise SetupRejected(f'Native automatic payment could not complete this cost ({status})')
    else:
        after = game.act(raw, action)
    return actor_view(game, after)


@contextmanager
def open_game(runtime, setup, *, visibility_mode=None):
    runtime = Path(runtime).resolve()
    options = {} if visibility_mode is None else dict(decklist_visibility=[visibility_mode] * 2)
    with _binding(runtime).DirectGame(setup.decks, seed=setup.engine_seed,
                                      starting_player=setup.starting_player, deck_rules='Freeform',
                                      proposal_affordability=True, library=runtime / 'librustmage.so', **options) as game:
        yield game, actor_view(game, game.observe(setup.starting_player))


@contextmanager
def replay_setup(runtime, setup, *, visibility_mode=None):
    with open_game(runtime, setup, visibility_mode=visibility_mode) as (game, raw):
        for action in setup.actions:
            if raw['outcome'] is not None:
                raise SetupRejected('Terminal game partway through setup prefix')
            raw = apply_action(game, raw, action)
        yield game, raw


def opening_decks(runtime, engine_seed, starting_player, hands, land_names, *, size=28):
    """Place role cards in native opening-hand slots; all subsequent draws are lands.

    The probe uses the actual seeded shuffle and exposes no extra observations to
    the actors. In the pinned engine initial object IDs index the two input decks.
    """
    sizes = [size, size] if isinstance(size, int) else list(size)
    if (len(sizes) != 2 or min(sizes) < 8 or len(hands) != 2 or len(land_names) != 2
            or any(len(hand) > 7 for hand in hands)):
        raise ValueError('Expected two hands of at most seven cards and at least eight cards per deck')
    sources = [[lands] if isinstance(lands, str) else list(lands) for lands in land_names]
    if any(not palette or not set(palette) <= BASIC_LANDS for palette in sources):
        raise ValueError('Expected at least one basic land per seat')
    decks = [[palette[i % len(palette)] for i in range(n)] for palette, n in zip(sources, sizes)]
    probe = Setup(engine_seed, starting_player, decks, [], {})
    with open_game(runtime, probe) as (game, _):
        for seat, cards in enumerate(hands):
            owner = f'P{seat}'
            hand_slots = sorted(obj['id'] - sizes[0] * seat for obj in game.observe(owner)['objects']
                                if obj['zone'] == 'Hand' and obj['owner'] == owner)
            if len(hand_slots) != 7 or any(not 0 <= i < sizes[seat] for i in hand_slots):
                raise SetupRejected('The pinned shuffle probe did not yield seven valid opening slots')
            # Avoid correlating a card's battlefield ID with its role in the recipe.
            random.Random(f'{engine_seed}:{owner}:opening').shuffle(hand_slots)
            palette = sources[seat]
            for n, slot in enumerate(hand_slots):
                decks[seat][slot] = cards[n] if n < len(cards) else palette[(n - len(cards)) % len(palette)]
    return decks


def _field(raw):
    return [obj for obj in raw['objects']
            if obj['zone'] == 'Battlefield' and obj['kinds'] & 1]


def _setup_attack(raw, actions, floor, *, avoid_lifelink=False):
    # Earlier unblocked attacks establish real life totals. Spare the opponent
    # at least the chosen life floor so both players reach the puzzle.
    opponent = 1 - int(raw['actor'][1])
    by_id = {obj['id']: obj for obj in _field(raw)}

    def damage(card):
        obj = by_id[card]
        return obj['power'] * (2 if obj['keywords'] & 1024 else 1)

    available = raw['players'][opponent]['life'] - floor
    available -= sum(damage(entry['card']) for entry in raw['attack_declarations'])
    legal = [a for a in actions if a['kind'] == 'Attack' and damage(a['card']) <= available
             and not (avoid_lifelink and by_id[a['card']]['keywords'] & 64)]
    return min(legal, key=lambda a: by_id[a['card']]['name'], default=None)


def setup_choice(raw):
    """Finish incidental setup prompts, using only offered native actions.

    These choices put the example into position. They are replayed in the
    saved prefix and receive no policy labels.
    """
    if raw['decision'] in ('priority', 'attackers', 'blockers', 'pay_costs'):
        return None
    offered = raw['actions']
    for kind in ('FinishTargets', 'DeclineTarget', 'FinishQueue', 'FinishLibrarySelection',
                 'FinishSearch', 'FinishGraveyardReturn', 'Pass'):
        action = next((a for a in offered if a['kind'] == kind), None)
        if action is not None:
            return action
    for a in offered:
        if (a['kind'] not in ('Concede', 'BackUp', 'Mulligan')
                and not a['kind'].startswith(('Cancel', 'Undo', 'Reset'))):
            return a
    return None


def _develop(raw, ordered_lands):
    actions = raw['actions']
    if raw['decision'] == 'pay_costs' and raw.get('payment_request') is not None:
        return AUTO_PAY
    if raw['decision'] == 'priority' and raw['actor'] == raw['active'] and raw['step'] == 'Main1':
        by_id = {obj['id']: obj for obj in raw['objects']}
        land_plays = [a for a in actions if a['kind'] == 'PlayLand']
        if land_plays:
            # Accumulate the palette's colors evenly when setting up a two-color board.
            landed = [obj['name'] for obj in by_id.values() if obj['zone'] == 'Battlefield'
                      and obj['controller'] == raw['actor'] and obj['name'] in BASIC_LANDS]
            return min(land_plays, key=lambda a: (landed.count(by_id[a['card']]['name']),
                                                  ordered_lands.index(by_id[a['card']]['name'])))
        spell = min((a for a in actions if a['kind'] == 'AnnounceCast'),
                    key=lambda a: by_id[a['card']]['name'], default=None)
        if spell is not None:
            return spell
    if raw['decision'] == 'discard':
        basics = {o['id'] for o in raw['objects'] if o['name'] in BASIC_LANDS}
        land = next((a for a in actions if a['kind'] == 'Discard' and a['card'] in basics), None)
        if land:
            return land
    for kind in ('Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass',
                 'FinishTargets', 'ChooseTarget', 'FinishQueue', 'PutTrigger', 'ChooseTrigger',
                 'ChooseOptional', 'Discard'):
        action = next((a for a in actions if a['kind'] == kind), None)
        if action:
            return action
    incidental = setup_choice(raw)
    if incidental is not None:
        return incidental
    raise SetupRejected(f"Unsupported setup decision {raw['decision']}")


def combat_board(raw):
    """ID-independent relative creature state for deduplication and paired evaluation."""
    field = _field(raw)
    attackers = {int(entry['card']) for entry in raw['attack_declarations']}
    board = []
    for seat in (raw['active'], 'P1' if raw['active'] == 'P0' else 'P0'):
        members = [(o['name'], o['power'], o['toughness'], o['keywords'], o['tapped'],
                    o['summoning_sick'], o['damage'], o['id'] in attackers)
                   for o in field if o['controller'] == seat]
        board.append(sorted(members))
    return board


def _combat_tags(raw):
    board = combat_board(raw)
    side_shapes = []
    for side in board:
        fliers = sum(bool(row[3] & 1) for row in side)
        mobility = 'ground' if not fliers else 'flying' if fliers == len(side) else 'mixed'
        side_shapes.append(f'{len(side)}-{mobility}')
    return dict(
        structure=' vs '.join(side_shapes),
        # Both components are relative to the active player. Acquisition order,
        # actor seat, and physical object IDs cannot move siblings across splits.
        role_signature=[sorted(row[1:4] for row in side) for side in board],
        card_combination=[sorted(row[0] for row in side) for side in board],
        attackers=len(board[0]), defenders=len(board[1]),
        flyers=sum(bool(row[3] & 1) for side in board for row in side),
        roles=sorted(row[0] for side in board for row in side),
        life=[p['life'] for p in raw['players']],
    )


def generate_combat(runtime, seed, *, decision=None, variant='base', controlled_race=False, matchup=None):
    """Generate one independently sampled, legally reached combat declaration.

    Before the root both players deploy all creatures from their hands. Their
    remaining cards are basic lands. A caller may reject this board if its
    solved decisions are uninformative or its tactical search exceeds budget.
    """
    if decision not in (None, 'attackers', 'blockers'):
        raise ValueError('Choose attackers or blockers')
    if variant not in ('base', 'pressure', 'seat_swap'):
        raise ValueError('Choose base, pressure, or seat_swap')
    rng = random.Random(seed)
    purpose = decision or rng.choice(('attackers', 'blockers'))
    focus = rng.randrange(2)
    starting = rng.randrange(2)
    standard_combat_pool(runtime)
    hands, palettes, matchup = sample_combatants(rng, focus, purpose, matchup=matchup, controlled_race=controlled_race)
    engine_seed = rng.getrandbits(64)
    floors = [rng.choice((1, 2, 4, 6, 10, 15, 20)) for _ in range(2)]
    extra_cycles = rng.choice((0, 0, 1, 2, 3, 4, 5))
    pressure_seat = rng.randrange(2)
    if controlled_race:
        # Propose a chump-block threshold or a race threshold while retaining
        # the same decks, creatures and turn in both games. The solver alone
        # determines whether the changed life total really reverses the answer.
        pressure_seat = 1 - focus
        floors[pressure_seat] = rng.choice((1, 20))
        extra_cycles = rng.choice((5, 6, 7, 8))
    if variant == 'pressure':
        floors[pressure_seat] = 20 if floors[pressure_seat] <= 10 else 1
    elif variant == 'seat_swap':
        focus, starting = 1 - focus, 1 - starting
        hands, palettes = hands[::-1], palettes[::-1]
        floors.reverse()
    starting_player = f'P{starting}'
    decks = opening_decks(runtime, engine_seed, starting_player, hands, palettes)
    setup = Setup(engine_seed, starting_player, decks, [],
                  {'family': 'combat', 'decision': purpose, 'variant': variant,
                   'combat_matchup': matchup, 'card_pool_sha256': standard_pool_provenance()['pool_sha256']})
    expected = [sorted(hand) for hand in hands]
    target_turn = None
    chosen_attacks = None
    with open_game(runtime, setup) as (game, raw):
        for _ in range(2200):
            if raw.get('outcome') is not None or raw['turn'] > 48:
                break
            turn = raw['turn']
            if (target_turn is None and raw['decision'] == 'attackers'
                    and all(sorted(o['name'] for o in _field(raw) if o['controller'] == f'P{i}') == names
                            for i, names in enumerate(expected))):
                # Give each seat an untap after a full board has been established.
                target_turn = turn + 2 + int(raw['active'] != f'P{focus}') + 2 * extra_cycles
            if target_turn is not None and turn > target_turn:
                raise SetupRejected('No legal decision for the requested combat')
            actions = raw['actions']
            action = None
            if turn == target_turn and raw['decision'] == purpose:
                kind = 'Attack' if purpose == 'attackers' else 'Block'
                if not any(a['kind'] == kind for a in actions):
                    raise SetupRejected(f'No eligible {kind} at reached boundary')
                setup.tags.update(_combat_tags(raw))
                return setup
            if raw['decision'] == 'attackers':
                if turn == target_turn:
                    if chosen_attacks is None:
                        names = {o['id']: o['name'] for o in _field(raw)}
                        eligible = sorted((a['card'] for a in actions if a['kind'] == 'Attack'),
                                          key=names.__getitem__)
                        if not eligible:
                            raise SetupRejected('No eligible attacker in blocker setup')
                        chosen_attacks = rng.sample(eligible, rng.randint(1, len(eligible)))
                    if chosen_attacks:
                        card = chosen_attacks.pop()
                        action = next((a for a in actions if a['kind'] == 'Attack' and a['card'] == card), None)
                        if action is None:
                            raise SetupRejected('Selected attack no longer legal')
                elif target_turn is None or turn < target_turn - 1:
                    allowed = actions
                    floor = floors[1 - int(raw['actor'][1])]
                    if controlled_race:
                        # Give both histories the same first combat-damage marks.
                        # Subsequent pressure attacks use already marked bodies,
                        # so even this native object-history bit can stay equal.
                        warm = target_turn is None or turn < target_turn - 2 * extra_cycles
                        marked = {o['id'] for o in _field(raw) if o['dealt_combat_damage_this_incarnation']}
                        allowed = [a for a in actions if a['kind'] == 'Attack' and (a['card'] in marked) != warm]
                        if warm:
                            floor = 1
                    action = _setup_attack(raw, allowed, floor, avoid_lifelink=controlled_race)
            if action is None:
                action = _develop(raw, palettes[int(raw['actor'][1])])
            raw = apply_action(game, raw, action)
            setup.actions.append(action)
    raise SetupRejected('Game ended or exceeded the setup turn budget')
