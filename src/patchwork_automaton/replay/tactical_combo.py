"""Full-deck combo drills built from legal game histories and bounded native searches."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random

from .tactical_card_roles import LANDS, named_card
from .tactical_combo_decks import SHELLS, build, choose_package, combo_groups, combo_partition, opponent, packages
from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, setup_choice
from .tactical_spells import _Ungraded, _choose, _moves, _target_card, solve_spell
from .tactical_spell_roles import burn_amount, spell_candidates


FAMILIES = ('combo_execution', 'combo_threshold', 'combo_assembly', 'combo_development',
            'combo_interaction', 'combo_recovery', 'combo_pivot')


def _default(view):
    if view['decision'] == 'pay_costs':
        return AUTO_PAY
    return _choose(view['actions'], 'Keep', 'FinishOpeningHand', 'Pass', 'FinishAttackers', 'FinishBlockers') or setup_choice(view)


def _play(game, view, action, setup=None):
    if action is None:
        raise SetupRejected(f'Unsupported combo setup prompt {view["decision"]}')
    if setup is not None:
        setup.actions.append(action)
    return apply_action(game, view, action)


@lru_cache(maxsize=64)
def _slots(runtime, seed, start, draws):
    """Discover the native shuffle via ordinary draw steps on an all-basic probe."""
    probe = Setup(seed, start, [['Plains'] * 60, ['Plains'] * 60], [], {})
    with open_game(runtime, probe) as (game, raw):
        order = []
        seen = set()
        for seat in range(2):
            ids = sorted(o['id'] for o in game.observe(f'P{seat}')['objects'] if o['zone'] == 'Hand')
            if len(ids) != 7 or any(not 0 <= i - 60 * seat < 60 for i in ids):
                raise SetupRejected('Unexpected native opening-hand object IDs')
            random.Random(f'{seed}:opening:{seat}').shuffle(ids)
            order.append(ids)
            seen.update(ids)
        for _ in range(1500):
            seat = int(raw['actor'][1])
            for obj in raw['objects']:
                if obj['zone'] == 'Hand' and obj['id'] not in seen:
                    seen.add(obj['id'])
                    order[seat].append(obj['id'])
            if min(map(len, order)) >= draws:
                return [[i - 60 * j for i in arr] for j, arr in enumerate(order)]
            move = _choose(raw['actions'], 'PlayLand', 'Discard') or _default(raw)
            raw = _play(game, raw, move)
    raise SetupRejected('Could not resolve native shuffle slots')


def _rig(deck, slots, pattern, rng):
    """Condition an opening and early draws without changing the sixty-card multiset."""
    rest = list(deck)
    basics = [n for n in LANDS if n in rest]
    given = Counter()
    result = [None] * 60
    for i, name in zip(slots[:len(pattern)], pattern, strict=True):
        if name is None:
            name = min((n for n in basics if n in rest), key=lambda n: given[n] / deck.count(n), default=None)
        if name is None or name not in rest:
            raise SetupRejected('Deck cannot supply the proposed opening')
        rest.remove(name)
        given[name] += 1
        result[i] = name
    rng.shuffle(rest)
    return [rest.pop() if name is None else name for name in result]


def _offered(raw, kind, names):
    objects = {o['id']: o['name'] for o in raw['objects']}
    return next((a for name in names for a in raw['actions']
                 if a['kind'] == kind and objects.get(a.get('card')) == name), None)


def _field(raw, side):
    return [o for o in raw['objects'] if o['controller'] == side and o['zone'] == 'Battlefield']


def _land(raw, colors):
    field = Counter(o['name'] for o in _field(raw, raw['actor']))
    return _offered(raw, 'PlayLand', sorted(colors, key=lambda name: (field[name], colors.index(name))))


def _tags_package(tags):
    found = next((p for p in packages() if (p.engine, p.partner, p.vessel) ==
                  (tags['engine'], tags['partner'], tags.get('vessel'))), None)
    if found is None:
        raise ValueError('Unknown native combo package')
    return found


def diversity(setup):
    pkg = _tags_package(setup.tags)
    return combo_groups(setup.decks, setup.tags['pilot'], pkg)


def _recipe(rng, pkg, shell, family, enemy_chip, removal):
    life = pkg.mechanism == 'life_feedback'
    copying = pkg.mechanism == 'spell_copy'
    # The last piece of a life loop can be deployed immediately before combat.
    # Instant engines finish on an empty final main or in response to interaction.
    goal = rng.choice((1, 2, 3, 4, 5, 6)) if family != 'combo_threshold' else rng.choice((2, 5, 9, 13))
    if life:
        goal = rng.choice((6, 10, 14, 18))
    early = [shell.chip]
    if pkg.vessel:
        early.append(pkg.vessel)
    if not copying and family != 'combo_development':
        early.append(pkg.engine)
    held = [pkg.partner]
    if copying or family == 'combo_development':
        held.append(pkg.engine)
    if life and family in ('combo_interaction', 'combo_recovery'):
        # The opponent removes one half before the remaining half is deployed.
        early.append(pkg.partner)
        held = [pkg.partner]
    if family == 'combo_recovery' and not copying:
        held.append(shell.recover or pkg.engine)
    if family == 'combo_interaction' and shell.protection and rng.randrange(4) != 0:
        held.append(shell.protection)
    if copying and family in ('combo_recovery', 'combo_interaction'):
        raise SetupRejected('This disruption template targets a permanent engine')
    missing = None
    if family == 'combo_assembly':
        missing = rng.choice((pkg.engine, pkg.partner))
        early = [n for n in early if n != missing]
        held = [n for n in held if n != missing] + [shell.selector]
        other = pkg.partner if missing == pkg.engine else pkg.engine
        if other not in early and other not in held:
            held.append(other)
    if family in ('combo_pivot', 'combo_development', 'combo_recovery') and len(early + held) < 7 and rng.randrange(2):
        from .tactical_combo_decks import support
        role = {'pressure': 'early', 'selection': 'selection', 'interaction': 'answers'}[shell.style]
        candidates = sorted((set(shell.deck) - set(early + held)) & {c.name for c in support()[role]})
        if candidates:
            held.append(rng.choice(candidates))
    if family == 'combo_threshold' and not life and not pkg.vessel:
        burn = {c.name: burn_amount(c) for c in spell_candidates('burn_any')}
        trigger = 2 if 'deals 2 damage' in named_card(pkg.engine).oracle_text or pkg.mechanism == 'tap_untap' else 1
        amount = 2 * burn[pkg.partner] if copying else burn.get(pkg.partner, 0) + trigger
        power = named_card(shell.chip).power
        goal = 20 - ((20 - amount + power - 1) // power) * power
        if goal <= 0:
            raise SetupRejected('Chip creature cannot reach this damage threshold')
    enemy = [removal] if family in ('combo_interaction', 'combo_recovery') else []
    if family in ('combo_development', 'combo_pivot') or rng.randrange(3) == 0:
        enemy.append(enemy_chip)
    return early, held, enemy, goal, missing


def pilot_build(rng, seed, package=None, mechanism=None):
    pkg = package or choose_package(rng, mechanism)
    style = rng.choice(SHELLS)
    number = rng.randrange(64)
    # Repeated builds provide matchup and shuffle replicates. A quarter of
    # proposals use a fresh build seed so larger runs keep finding new lists.
    if number >= 48:
        number = f'fresh:{seed}'
    return pkg, build(pkg, style, number)


def generate_combo(runtime, seed, family, *, variant='base', package=None, mechanism=None, opening='mixed',
                   deck_seed=None, opponent_seed=None, partition_request=None):
    if family not in FAMILIES:
        raise ValueError('Unknown combo routine')
    rng = random.Random(seed)
    pkg, shell = pilot_build(rng if deck_seed is None else random.Random(deck_seed),
                             seed if deck_seed is None else deck_seed, package, mechanism)
    if not certified(runtime, pkg):
        raise SetupRejected('Package failed its native joint-payoff witness')
    if partition_request:
        # Deck identity reservations can be checked before any setup turns. Draw
        # opponents independently so a rejected support card cannot discard an
        # otherwise compatible pilot. Each retained list is still a full build.
        part, holdout = partition_request
        def compatible(deck):
            return not holdout or all(holdout.by_name[name] in ('training', part) for name in set(deck))
        if not compatible(pkg.names) or (int(pkg.key[:8], 16) % 5 == 0) != (part == 'test'):
            raise SetupRejected('Package reserved for another partition')
        for _ in range(32):
            if compatible(shell.deck):
                break
            _, shell = pilot_build(rng, rng.getrandbits(64), pkg)
        else:
            raise SetupRejected('No compatible pilot build in bounded partition sampling')
        for _ in range(32):
            enemy_deck, enemy_chip, removal = opponent(rng)
            if compatible(enemy_deck):
                break
        else:
            raise SetupRejected('No compatible opponent in bounded partition sampling')
        meta = combo_groups((shell.deck, enemy_deck), 0, pkg)
        if combo_partition(meta, None)[0] != part:
            raise SetupRejected('Build reserved for another partition')
    else:
        enemy_deck, enemy_chip, removal = opponent(rng if opponent_seed is None else random.Random(opponent_seed))
    side = rng.randrange(2)
    start = rng.choice(('P0', 'P1'))
    engine_seed = rng.getrandbits(64)
    early, held, enemies, goal, missing = _recipe(rng, pkg, shell, family, enemy_chip, removal)
    if variant != 'base' and (variant != 'pressure' or family != 'combo_threshold'):
        raise SetupRejected('Unsupported combo variant')
    colors = [[n for n in LANDS if n in deck] for deck in (shell.deck, enemy_deck)]
    decklists = [list(shell.deck), list(enemy_deck)]
    natural = opening == 'natural' or (opening == 'mixed' and rng.randrange(8) == 0)
    if natural:
        for deck in decklists:
            rng.shuffle(deck)
    else:
        slots = _slots(runtime, engine_seed, start, 22)
        mine = early + held
        if len(mine) > 7:
            raise SetupRejected('Required opening exceeds seven cards')
        # Place an actual partner in reach of the selection spell. The exact
        # timing and the visible choice are checked again on the native prompt.
        pattern = mine + [None] * (22 - len(mine))
        if family == 'combo_assembly':
            alternatives = [n for n in shell.deck if n not in (*mine, missing, *BASIC_LANDS)]
            distractor = rng.choice(alternatives)
            for i in (11, 15, 19):
                pattern[i] = missing
            pattern[12] = distractor
        decklists = [_rig(shell.deck, slots[side], pattern, rng),
                     _rig(enemy_deck, slots[1-side], enemies + [None] * (22-len(enemies)), rng)]
    if side:
        decklists.reverse()
    setup = Setup(engine_seed, start, decklists, [], dict(
        family=family, pilot=side, engine=pkg.engine, partner=pkg.partner, shell=shell.style,
        vessel=pkg.vessel, opening='natural' if natural else 'conditioned', structure=pkg.mechanism))
    if package is not None or mechanism is not None or opening != 'mixed' or deck_seed is not None or opponent_seed is not None or partition_request:
        # Explicitly selecting a package or start consumes a different random
        # sequence from unrestricted sampling at the same user seed.
        setup.tags['specified_sampling'] = [package is not None, mechanism, opening, deck_seed, opponent_seed]
        if partition_request:
            setup.tags['specified_sampling'].extend([part, holdout.seed if holdout else None])
    pilot, other = f'P{side}', f'P{1-side}'
    disrupted = False
    declared_disruption = False
    pressure_offset = 0
    # Use the real chip creature to set the opposing clock. Native current life
    # determines admission. The desired floor never enters the policy input.
    with open_game(runtime, setup) as (game, raw):
        chip = shell.chip
        if natural:
            # Use an actual early threat from this hand whenever it can supply
            # the clock. Natural matchups keep the engine's original shuffle.
            from .tactical_combo_decks import chip_cards
            eligible = {c.name for c in chip_cards()}
            hand = sorted(o['name'] for o in game.observe(pilot)['objects'] if o['zone'] == 'Hand' and o['name'] in eligible)
            if hand:
                chip = rng.choice(hand)
                early[0] = chip
        for _ in range(1600):
            if raw['outcome'] or raw['turn'] > 40:
                break
            own = raw['actor'] == pilot
            active = raw['active'] == pilot
            menu, dec, step = raw['actions'], raw['decision'], raw['step']
            obj = {o['id']: o for o in raw['objects']}
            board = _field(raw, pilot)
            names = {o['name'] for o in board}
            hp = raw['players'][1-side]['life'] - pressure_offset
            ready = set(early) <= names
            # An empty package-only battlefield with summoning sickness cannot
            # demonstrate a repeatable tap ability or a combat fallback yet.
            mature = any(o['name'] == chip and not o['summoning_sick'] for o in board)
            timing = 'Main1' if family == 'combo_pivot' or (pkg.mechanism == 'life_feedback' and family != 'combo_development') else 'Main2'
            limit = goal if family == 'combo_threshold' else goal + named_card(chip).power
            scheduled = ready and mature and (hp <= limit or family in ('combo_development', 'combo_assembly'))
            move = None
            if family == 'combo_assembly' and own and dec in ('library_selection', 'library_choice', 'select_library'):
                packet = raw.get('library_selection') or {}
                visible = {o['name'] for o in packet.get('remaining', [])}
                held_names = {o['name'] for o in obj.values() if o['zone'] == 'Hand' and o['owner'] == pilot}
                if (missing not in visible or len(visible) < 2 or
                        not (set(pkg.names) - {missing}) <= (names | held_names)):
                    raise SetupRejected('The visible search misses the required piece or alternatives')
                return setup
            if family == 'combo_interaction' and own and declared_disruption and raw['stack'] and dec == 'priority':
                return setup
            if declared_disruption and not raw['stack'] and dec == 'priority' and pkg.engine not in names:
                disrupted = True
            if dec == 'priority':
                if raw['actor'] == raw['active'] and not raw['stack'] and step in ('Main1','Main2'):
                    move = _land(raw, colors[0 if own else 1])
                    if own:
                        if move is None and active and step == timing and (scheduled or disrupted):
                            if family == 'combo_assembly':
                                move = _offered(raw, 'AnnounceCast', [shell.selector])
                            elif family == 'combo_recovery' and disrupted:
                                if _offered(raw, 'AnnounceCast', held):
                                    return setup
                            elif family not in ('combo_interaction', 'combo_recovery') and (
                                    _offered(raw, 'AnnounceCast', held) or
                                    (pkg.vessel and _offered(raw, 'AnnounceActivate', [pkg.vessel]))):
                                return setup
                        if move is None and not disrupted:
                            move = _offered(raw, 'AnnounceCast', [n for n in early if n not in names])
                    elif move is None and enemy_chip in enemies and not any(o['name'] == enemy_chip for o in _field(raw, other)):
                        move = _offered(raw, 'AnnounceCast', [enemy_chip])
                if (not own and active and step == timing and scheduled and not raw['stack'] and not declared_disruption
                        and family in ('combo_interaction', 'combo_recovery')):
                    move = _offered(raw, 'AnnounceCast', [removal])
                    declared_disruption = move is not None
            elif dec == 'targets' and not own and declared_disruption:
                ids = {o['id'] for o in board if o['name'] == pkg.engine}
                move = next((a for a in menu if _target_card(a) in ids), None)
                if move is None:
                    raise SetupRejected('Chosen removal cannot target the engine')
            elif dec == 'attackers' and own:
                move = next((a for a in menu if a['kind'] == 'Attack' and obj[a['card']]['name'] == chip
                             and hp - obj[a['card']]['power'] >= goal), None)
                if move and variant == 'pressure' and not pressure_offset:
                    pressure_offset = obj[move['card']]['power']
                    move = _choose(menu, 'FinishAttackers')
            elif dec == 'discard':
                expendable = [o['name'] for o in obj.values() if o['zone'] == 'Hand' and o['name'] not in (*early, *held, removal)]
                move = _offered(raw, 'Discard', expendable)
            raw = _play(game, raw, move or _default(raw), setup)
    raise SetupRejected('Combo decision unreachable in the legal setup horizon')



@lru_cache(maxsize=512)
def _certificate(runtime, pkg):
    """Isolate both pieces, execute their effects and observe their joint native payoff."""
    from .tactical_setup import opening_decks
    burn = {c.name: burn_amount(c) for c in spell_candidates('burn_any')}
    colors = [n for n in LANDS if any(n in named_card(card).lands for card in pkg.names)]
    seed = 227
    setup = Setup(seed, 'P0', opening_decks(runtime, seed, 'P0', [list(pkg.names), []],
                                            [colors, ['Island']]), [], {})
    stage = 'develop'
    start_life = None
    target = None
    first_loss = None
    attack_turn = None
    with open_game(runtime, setup) as (game, raw):
        for _ in range(900):
            mana = raw['decision'] == 'pay_costs'
            menu = raw['actions']
            if raw['outcome']:
                if pkg.mechanism == 'life_feedback' and stage == 'attack' and raw['outcome'] == {'Winner': 'P0'}:
                    return True
                break
            if attack_turn is not None and raw['turn'] != attack_turn:
                return False
            field = {o['name']: o for o in _field(raw, 'P0')}
            engine = field.get(pkg.engine)
            empty = not raw['stack'] and not raw.get('resolving') and not raw.get('waiting_triggers')
            move = None
            if raw['actor'] == 'P0' and raw['decision'] == 'priority':
                main = raw['active'] == 'P0' and raw['step'] == 'Main1'
                if stage == 'develop' and main and empty:
                    move = _land(raw, colors)
                    if move is None and engine is None and pkg.mechanism != 'spell_copy':
                        move = _offered(raw, 'AnnounceCast', [pkg.engine])
                    if move is None and pkg.mechanism == 'life_feedback':
                        if engine and pkg.partner not in field:
                            move = _offered(raw, 'AnnounceCast', [pkg.partner])
                        elif engine and not engine['summoning_sick'] and pkg.partner in field:
                            stage = 'attack'
                    if move is None and pkg.vessel and engine:
                        if pkg.vessel not in field:
                            move = _offered(raw, 'AnnounceCast', [pkg.vessel])
                        elif len([o for o in _field(raw, 'P0') if o['name'] in BASIC_LANDS and not o['tapped']]) >= 8:
                            start_life = raw['players'][1]['life']
                            stage = 'first_sacrifice'
                    if move is None and not pkg.vessel and pkg.mechanism != 'life_feedback' and (
                            (engine and not engine['summoning_sick']) or pkg.mechanism == 'spell_copy'):
                        # Wait until the copy and its target are jointly affordable.
                        lands = Counter(o['name'] for o in _field(raw, 'P0') if o['name'] in BASIC_LANDS and not o['tapped'])
                        spells = [named_card(pkg.partner)] + ([] if engine else [named_card(pkg.engine)])
                        if (sum(lands.values()) >= sum(c.mana_value for c in spells) and
                                all(lands[land] >= sum(c.mana_cost.count('{' + symbol + '}') for c in spells)
                                    for symbol, land in zip('WUBRG', LANDS))):
                            start_life = raw['players'][1]['life']
                            stage = 'first_tap' if pkg.mechanism == 'tap_untap' else 'fuel'
                if stage in ('first_sacrifice', 'second_sacrifice') and main and empty and pkg.vessel in field:
                    move = _offered(raw, 'AnnounceActivate', [pkg.vessel]) or _offered(raw, 'Activate', [pkg.vessel])
                    if move:
                        stage = 'return_vessel' if stage == 'first_sacrifice' else 'measure_recursion'
                elif stage == 'return_vessel' and main and empty and pkg.vessel not in field:
                    first_loss = raw['players'][1]['life']
                    if first_loss >= start_life:
                        return False
                    move = _offered(raw, 'AnnounceCast', [pkg.partner])
                    if move:
                        stage = 'second_sacrifice'
                elif stage == 'measure_recursion' and empty:
                    return pkg.vessel not in field and raw['players'][1]['life'] < first_loss
                elif stage in ('first_tap', 'second_tap') and engine and empty:
                    move = _offered(raw, 'AnnounceActivate', [pkg.engine])
                    if move:
                        stage = 'fuel' if stage == 'first_tap' else 'measure'
                elif stage == 'fuel' and empty and main:
                    move = _offered(raw, 'AnnounceCast', [pkg.partner])
                    if move:
                        target = 'P1' if pkg.partner in burn else 'engine'
                        stage = {'spell_copy':'copy', 'tap_untap':'second_tap', 'cast_triggers':'measure'}[pkg.mechanism]
                elif stage == 'copy' and any(entry['source']['card'] == pkg.partner for entry in raw['stack']):
                    move = _offered(raw, 'AnnounceCast', [pkg.engine])
                    if move:
                        target, stage = 'stack', 'measure'
                elif stage == 'measure' and empty and main:
                    extra = (2 if pkg.mechanism == 'tap_untap' else
                             burn[pkg.partner] if pkg.mechanism == 'spell_copy' else 1)
                    return start_life - raw['players'][1]['life'] >= burn.get(pkg.partner, 0) + extra
                if stage in ('second_tap', 'copy', 'measure') and raw['active'] == 'P0' and raw['step'] == 'BeginCombat':
                    return False
            elif raw['decision'] == 'attackers' and stage == 'attack':
                move = _offered(raw, 'Attack', [pkg.engine])
                if move:
                    # Plain combat damage cannot kill the untouched opponent here.
                    if raw['players'][1]['life'] <= field[pkg.engine]['power']:
                        return False
                    attack_turn = raw['turn']
            elif raw['decision'] == 'targets':
                for a in menu:
                    t = a.get('target', {})
                    candidate = next((o for o in raw['objects'] if o['id'] == _target_card(a)), None)
                    if (t.get('Player') == 'P1' or (pkg.vessel and candidate and candidate['name'] == pkg.vessel and candidate['zone'] == 'Graveyard')
                            or (target == 'engine' and engine and _target_card(a) == engine['id'])
                            or (target == 'stack' and ('Spell' in t or 'Stack' in t))):
                        move = a
                        break
            elif raw['decision'] == 'discard':
                move = _offered(raw, 'Discard', colors)
            if move is None and not mana:
                move = _choose(menu, 'FinishModes', 'ChooseMode', 'KeepTargets', 'FinishTargets', 'FinishQueue')
            raw = _play(game, raw, move or _default(raw))
    return False


def certified(runtime, package):
    try:
        return _certificate(str(Path(runtime).resolve()), package)
    except SetupRejected:
        return False


def _witness_route(game, raw, pkg, actions):
    involved = set()
    attacked = False
    with game.clone() as branch:
        for action in actions:
            if action['kind'] == 'Attack':
                attacked = True
            if action['kind'] in ('AnnounceCast', 'AnnounceActivate', 'Activate'):
                involved.update(o['name'] for o in raw['objects'] if o['id'] == action.get('card'))
            for entry in raw['stack'] + (raw.get('waiting_triggers') or []):
                involved.add(entry['source']['card'])
            raw = apply_action(branch, raw, action)
    completed = set(pkg.names) <= involved
    return ('combo_and_combat' if attacked else 'combo') if completed else ('combat' if attacked else 'other')


def solve_combo(game, raw, setup, runtime, *, max_nodes, select_action=None):
    tags = setup.tags
    family = tags['family']
    pkg = _tags_package(tags)
    if raw['actor'] != f'P{tags["pilot"]}' or not certified(runtime, pkg):
        return dict(status='ungraded', reason='No native joint-payoff witness for this package and actor', nodes=0)
    pilot = raw['actor']
    seat = tags['pilot']
    turn = raw['turn']
    library = raw['players'][seat]['library_count']
    visible_selection = {o['id'] for o in (raw.get('library_selection') or {}).get('remaining', [])}
    preparing = family == 'combo_development'
    # Search the pilot's complete menu against a goldfish. Public disruption is
    # already on the stack in response exercises. Blockers minimize the pilot's
    # objective. No decision uses an opponent's unrevealed card.
    extra = {'PutTrigger', 'FinishQueue', 'ChooseMode', 'FinishModes', 'SelectMode', 'SelectLibrary', 'ChooseOffspring',
             'OrderLibraryBottom', 'AnnounceBeamMeUp', 'FinishStackTargets',
             'FinishLibrarySelection', 'ArrangeLibrary', 'Discard', 'ChooseEffect', 'ChoosePermanent',
             'DeclineTarget', 'SelectTarget', 'ChooseNewTargets', 'KeepTargets', 'AnnounceFlashback'}

    def moves(view, extras):
        if view['actor'] != pilot and view['decision'] == 'priority':
            return [next(a for a in view['actions'] if a['kind'] == 'Pass')]
        if view['actor'] != pilot and view['decision'] == 'discard':
            # The scripted opponent discards a basic at cleanup. Never search
            # their private alternatives to decide which pilot action to teach.
            move = _offered(view, 'Discard', LANDS)
            if move is None:
                raise _Ungraded('Goldfish discard would require a hidden spell choice')
            return [move]
        if view['actor'] != pilot and view['decision'] in ('library_selection', 'library_choice', 'search', 'scry', 'surveil'):
            raise _Ungraded('Opponent has a private library decision')
        # Selection prompts reveal a bounded group to the pilot at the root.
        # Refuse branches that reveal a further unknown draw or search.
        if view['actor'] == pilot and view['decision'] in ('library_selection', 'search', 'scry', 'surveil'):
            revealed = {o['id'] for o in (view.get('library_selection') or {}).get('remaining', [])}
            if family != 'combo_assembly' or view['decision'] != raw['decision'] or not revealed <= visible_selection:
                raise _Ungraded('Unobserved library information could change the combo choice')
        if view['players'][seat]['library_count'] < library - (len(visible_selection) if family == 'combo_assembly' else 0):
            raise _Ungraded('A future hidden draw could change the combo choice')
        return _moves(view, extras)

    def stop(view):
        if view['players'][seat]['library_count'] < library - (len(visible_selection) if family == 'combo_assembly' else 0):
            raise _Ungraded('A future hidden draw could change the combo choice')
        if family == 'combo_assembly':
            return view['actor'] == pilot and view['decision'] == 'priority' and not view.get('resolving') and not view['stack']
        if preparing:
            return view['turn'] > turn + 1 and view['actor'] == pilot  # next own upkeep, before the next draw
        return view['turn'] > turn or (view['step'] == 'End' and not view['stack']
                                       and not view.get('waiting_triggers') and not view.get('resolving'))

    def score(view, player):
        if view['outcome']:
            win = view['outcome']
            return (0 if win == 'Draw' else (1 if win['Winner'] == player else -1), 0, 0, 0)
        mine = [o for o in _field(view, player) if not o['kinds'] & 2]
        retained = view['players'][seat]['hand_count'] + len(mine)
        life = view['players'][seat]['life'] - view['players'][1-seat]['life']
        board_power = sum(o['power'] for o in mine if o['kinds'] & 1)
        if family == 'combo_assembly':
            available = {o['name'] for o in mine}
            available.update(o['name'] for o in view['objects'] if o['zone'] == 'Hand' and o['owner'] == player)
            return (0, len(available & set(pkg.names)), retained, life)
        if preparing:
            ready = len({o['name'] for o in mine} & set(pkg.names))
            held_spells = {o['name'] for o in view['objects'] if o['zone'] == 'Hand' and o['owner'] == player
                           and o['name'] in pkg.names and any(t in named_card(o['name']).type_line for t in ('Sorcery', 'Instant'))}
            ready += len(held_spells)
            return (0, ready, retained, life)
        return (0, retained, life, board_power)

    objective = ('resolve visible selection: result, distinct package pieces available, retained cards, life' if family == 'combo_assembly' else
                 'next own upkeep: result, installed permanents and held package spells, retained cards, life' if preparing else
                 'end of final main: result, retained cards, life differential, board power')
    result = solve_spell(game, raw, max_nodes=max_nodes, stop=stop, score=score, moves_fn=moves,
                         extra_action_kinds=extra, select_action=select_action, objective=objective)
    if result['status'] == 'verified':
        root = next((l for l in result['labels'] if not l['prefix']), None)
        if root is None:
            return dict(status='ungraded', reason='Indifferent combo root', nodes=result['nodes'])
        result['categories'] = sorted({a['kind'] for a in root['accepted_actions']})
        if family in ('combo_execution', 'combo_pivot') and result['score'][0] == 1:
            route = _witness_route(game, raw, pkg, result['witness'])
            result['categories'].append(route)
        else:
            route = None
        if family == 'combo_execution' and route not in ('combo', 'combo_and_combat'):
            return dict(status='ungraded', reason='No joint package lethal witnessed within this turn', nodes=result['nodes'])
        result['categories'].append('lethal' if result['score'][0] == 1 else 'assemble' if family == 'combo_assembly'
                                    else 'prepare' if preparing else 'short_of_lethal')
    return result
