"""Generate, partition, and audit independent native Magic decision positions."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .tactical_card_roles import named_card
from . import tactical_combo as combo
from .tactical_combo_decks import combo_partition
from .tactical_combat_roles import MATCHUPS
from .tactical_standard_pool import standard_pool_provenance, standard_role_cards
from .tactical_coverage import DiversityAudit
from .tactical_holdout import card_holdout
from .tactical_turn_choices import FAMILIES as TURN_FAMILIES, generate_turn_choice, solve_turn_choice
from .tactical_stack_choices import FAMILIES as STACK_CHOICE_FAMILIES, generate_stack_choice, solve_stack_choice
from .tactical_commitment import FAMILIES as COMMITMENT_FAMILIES, generate_commitment, solve_commitment
from .tactical_exchanges import FAMILIES as EXCHANGE_FAMILIES, generate_exchange, solve_exchange
from .tactical_selection import FAMILIES as SELECTION_FAMILIES, generate_selection, solve_selection
from .tactical_board_skills import FAMILIES as BOARD_FAMILIES, generate_board_skill, solve_board_skill
from .tactical_openings import FAMILIES as OPENING_FAMILIES, generate_opening, solve_opening
from .tactical_zones import FAMILIES as ZONE_FAMILIES, generate_zone_setup, solve_zone
from .tactical_planning import FAMILIES as PLANNING_FAMILIES, generate_planning, solve_planning
from .tactical_resources import FAMILIES as RESOURCE_FAMILIES, generate_resource_setup, solve_resource
from .tactical_protection import generate_protection, solve_protection
from .tactical_setup import SetupRejected, generate_combat, replay_setup
from .tactical_solver import solve_combat
from .tactical_spells import FAMILIES as SPELL_FAMILIES, MENU_VERSION, generate_spell_setup, menu_version, solve_spell

VERSION = 1
# Frozen membership of the F/G corpus, kept for reproduction and base-stage admission.
CONTROL_FAMILIES = (
    'combat', 'stack', 'timing', 'removal', 'protection', 'symmetry', 'expiring', 'land_sequencing',
    'landfall', 'ramp', 'life_resource', 'library_clock', 'hand_disruption', 'graveyard', 'bounce',
    'equipment', 'planeswalker', 'mulligan', 'bottom', 'anthem', 'sacrifice', 'modes', 'second_spell',
    'card_selection', 'playing_to_outs', 'sweeper_commitment', 'spell_batching', 'x', 'trigger_order',
    'combat_development', 'answer_allocation', 'combo_execution', 'combo_threshold', 'combo_assembly',
    'combo_development', 'combo_interaction', 'combo_recovery', 'combo_pivot',
)
FAMILIES = (*CONTROL_FAMILIES, 'etb_removal')
PARTITIONS = ('training', 'validation', 'test')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def runtime_fingerprint(runtime):
    runtime = Path(runtime)
    paths = {'library_sha256': 'librustmage.so', 'binding_sha256': 'python/rustmage.py',
             'encoder_library_sha256': 'libpatchwork_replay_converter.so',
             'schema_sha256': 'data/observation-schema.txt', 'catalogue_sha256': 'data/catalogue-identities.json'}
    pin = json.loads((runtime / 'runtime-pin.json').read_text())
    hashes = {key: file_hash(runtime / path) for key, path in paths.items()}
    if any(hashes[key] != pin['files'][path] for key, path in paths.items()) or pin['schema'] != 227:
        raise ValueError('Runtime artifacts do not match the schema-227 runtime pin')
    return dict(hashes, revision=pin['revision'], schema=pin['schema'])


def _position(raw):
    """Canonicalize the acting seat's visible zones, stack, choices and permissions."""
    actor = raw['actor']
    objects = {o['id']: o for o in raw['objects']}
    # Scry/surveil and library selections expose cards to the current actor in
    # a private prompt even when they are absent from the general objects table.
    for section in ('library_choice', 'library_selection', 'search_choice'):
        packet = raw.get(section) or {}
        for key in ('remaining', 'top', 'bottom', 'graveyard', 'selected', 'cards'):
            for obj in packet.get(key, []):
                if isinstance(obj, dict) and 'id' in obj and 'zone' in obj:
                    objects[obj['id']] = obj

    def describe(o):
        return (o['owner'] == actor, o['controller'] == actor, o['zone'], o['name'],
                o['kinds'], o['colors'], o['power'], o['toughness'], o['keywords'],
                o['damage'], o['tapped'], o['summoning_sick'], o['attacking'],
                tuple(sorted(o['counters'].items())))

    stack_ids = {entry['id']: i for i, entry in enumerate(raw['stack'])}
    def semantic(value, field=None):
        if isinstance(value, list):
            return [semantic(item, field) for item in value]
        if isinstance(value, dict):
            if 'id' in value and 'zone' in value and 'kinds' in value:
                return describe(value)
            if set(value) == {'card', 'generation'}:
                obj = objects.get(value['card'])
                if obj is None:
                    return ('unknown object',)
                return (describe(obj), obj['reference']['generation'] == value['generation'])
            if field == 'expiry' and set(value) == {'Turn'}:
                return ('turns until expiry', value['Turn'] - raw['turn'])
            return {k: semantic(v, k) for k, v in value.items()}
        if isinstance(value, str) and value in ('P0', 'P1'):
            return ('seat', value == actor)
        if type(value) is int:
            if field in ('Stack', 'Spell'):
                return ('stack', stack_ids.get(value, -1))
            if field in ('Card', 'Creature', 'Permanent', 'Object', 'card', 'blocker', 'attacker', 'source'):
                obj = objects.get(value)
                return describe(obj) if obj else ('unknown object',)
        return value

    def spell(entry):
        if entry is None:
            return None
        return (entry['source']['card'], entry['controller'] == actor, entry.get('kind'),
                entry.get('mode'), entry.get('x'), entry.get('cast') and entry['cast'].get('origin'),
                semantic([t['target'] for t in entry['targets']]))

    players = [raw['players'][int(actor[1])], raw['players'][1 - int(actor[1])]]
    prompt_fields = ('library_choice', 'library_selection', 'search_choice', 'target_library',
                     'mode_choices', 'x_choice', 'effect_choice', 'targeting_group',
                     'damage_assignment', 'known_library_top')
    result = dict(active=raw['active'] == actor, decision=raw['decision'], step=raw['step'],
                  hands=[p['hand_count'] for p in players], libraries=[p['library_count'] for p in players],
                  visible=sorted((describe(o) for o in raw['objects']), key=canonical),
                  mana=[p['mana'] for p in players],
                  attacks=sorted((semantic({'card': e['card'], 'defender': e['defender']})
                                  for e in raw['attack_declarations']), key=canonical),
                  blocks=sorted(((describe(objects[b]), describe(objects[a])) for b,a in raw['blocks']),
                                key=canonical),
                  stack=[spell(i) for i in raw['stack']], announcing=spell(raw.get('announcing')),
                  resolving=spell(raw.get('resolving')),
                  granted=sorted((semantic(e) for e in raw.get('exile_permissions', [])), key=canonical),
                  revealed=sorted((semantic(e) for e in raw.get('known_hand', [])), key=canonical),
                  prompts={k: semantic(raw[k]) for k in prompt_fields if raw.get(k)},
                  menu=sorted((semantic(a) for a in raw['actions']), key=canonical))
    if any(p['spells_cast_this_turn'] for p in players):
        result['spells_this_turn'] = [p['spells_cast_this_turn'] for p in players]
    result['life'] = [p['life'] for p in players]
    return result


def position_signature(raw):
    return digest(_position(raw))


def _view_without_life(raw):
    """Remove exactly life and opaque revision identifiers from the acting player's view."""
    state = dict(raw)
    del state['revision']
    state['players'] = [{k: v for k, v in p.items() if k != 'life'} for p in raw['players']]
    if raw.get('last_attempt_outcome'):
        state['last_attempt_outcome'] = {k: v for k, v in raw['last_attempt_outcome'].items()
                                         if k not in ('attempt_id', 'parent_attempt_id')}
    return state


def _changed_life(left, right):
    if _view_without_life(left) != _view_without_life(right):
        raise SetupRejected('another player-visible field differs')
    changed = [(i, a['life'], b['life']) for i, (a, b) in enumerate(zip(left['players'], right['players'], strict=True))
               if a['life'] != b['life']]
    if len(changed) != 1:
        raise SetupRejected('expected exactly one changed life total')
    return changed


def flip_evidence(left, right, first, second):
    """Validate one visible life change, identical legal root and disjoint best choices."""
    changed = _changed_life(left, right)
    if first['status'] != 'verified' or second['status'] != 'verified':
        raise SetupRejected('pair search was incomplete')
    if any(result['actor'] != raw['actor'] or result['decision'] != raw['decision']
           for raw, result in ((left, first), (right, second))):
        raise SetupRejected('graded actor or decision differs')
    # Physical cards have exactly the same IDs, controller, source, zone, and
    # characteristics in both views. Raw native action equality is meaningful.
    menu = {canonical(a) for a in first['offered_actions']}
    if menu != {canonical(a) for a in second['offered_actions']}:
        raise SetupRejected('strategic action sets differ')
    a = {canonical(x) for x in first['accepted_actions']}
    b = {canonical(x) for x in second['accepted_actions']}
    if not a or not b or not (a | b) <= menu or not a.isdisjoint(b):
        raise SetupRejected('optimal root actions overlap or are inaccessible')
    seat, before, after = changed[0]
    return dict(player=f'P{seat}', life=[before, after], distinct_root_moves=len(menu))


def classify_variant(variant, base_view, view, base_solution, solution):
    base_categories = set(base_solution['categories'])
    categories = set(solution['categories'])
    if variant == 'seat_swap':
        # Physical card IDs and player indices change seats. Compare the legal
        # choices in terms of the permanents and players they actually refer to.
        def accepted_menu(raw, result):
            return _position(dict(raw, actions=result['accepted_actions']))['menu']
        if (position_signature(view) != position_signature(base_view) or categories != base_categories
                or accepted_menu(view, solution) != accepted_menu(base_view, base_solution)):
            raise SetupRejected('failed seat-swap invariance')
        return 'invariance'
    if variant != 'pressure':
        raise SetupRejected('unknown sibling variant')
    _changed_life(base_view, view)
    try:
        flip_evidence(base_view, view, base_solution, solution)
    except SetupRejected:
        return 'line_flip' if categories.isdisjoint(base_categories) else 'overlap'
    return 'flip'


def pin_card_pool(setup, runtime):
    standard_role_cards(runtime)
    validate_pool_cards(setup)
    setup.tags['card_pool_sha256'] = standard_pool_provenance()['pool_sha256']
    setup.tags['tactical_menu_version'] = MENU_VERSION


def validate_pool_cards(setup):
    for name in {n for deck in setup.decks for n in deck}:
        try:
            named_card(name)
        except KeyError as exc:
            raise SetupRejected(f'Card outside pinned RustMage Standard catalogue: {name}') from exc


def parent_id(family, seed, decision, setup):
    key = [VERSION, family, seed, decision]
    if 'card_pool_sha256' in setup.tags:
        key.extend([setup.tags['card_pool_sha256'], setup.tags.get('combat_matchup'), setup.tags.get('challenge')])
    if 'tactical_menu_version' in setup.tags:
        key.append(setup.tags['tactical_menu_version'])
    if family in combo.FAMILIES:
        key.extend(setup.tags.get(k) for k in ('engine', 'partner', 'vessel', 'opening'))
        if 'specified_sampling' in setup.tags:
            key.extend([setup.engine_seed, setup.tags['specified_sampling']])
    return digest(key)


def decision_card_roles(raw, setup):
    """Measure which cards actually provide the choice, separately from board filler."""
    roles = defaultdict(set)
    objects = {obj['id']: obj for obj in raw['objects']}
    for action in raw['actions']:
        kind = action['kind']
        if kind in ('AnnounceCast', 'AnnounceActivate', 'Activate', 'AnnounceExile', 'PlayLand', 'Bottom', 'Attack', 'AttackPlaneswalker', 'Block'):
            obj = objects.get(action.get('card', action.get('blocker')))
            if obj:
                roles[kind].add(obj['name'])
        if kind == 'ChooseTarget':
            target = action.get('target', {})
            for field in ('Card', 'Permanent', 'Creature', 'Planeswalker'):
                obj = objects.get(target.get(field))
                if obj:
                    roles['legal target'].add(obj['name'])
        if kind == 'Block' and (attacker := objects.get(action.get('attacker'))):
            roles['attacker to block'].add(attacker['name'])
    for label in ('announcing', 'resolving', 'stack', 'waiting_triggers'):
        entries = raw.get(label)
        if entries is None:
            continue
        for entry in entries if isinstance(entries, list) else [entries]:
            name = (entry.get('source') or {}).get('card')
            if isinstance(name, str):
                role = 'waiting trigger source' if label == 'waiting_triggers' else 'source on stack'
                roles[role].add(name)
    # Named strategic roles explicitly chosen by the generator can be absent
    # from the immediate action (e.g. a visible payoff for a second spell).
    for key in ('source', 'producer', 'public_payoff', 'payoff', 'permanent', 'equipment', 'spell',
                'resource', 'exiled', 'outlet', 'selection_source', 'interaction', 'landfall_payoff',
                'mana_creature', 'development_payoff', 'tapped_land', 'team_bonus', 'protection_threat'):
        name = setup.tags.get(key)
        if isinstance(name, str):
            roles[key].add(name)
    if raw['decision'] in ('mulligan', 'bottom'):
        roles['opening hand'].update(o['name'] for o in objects.values() if o['zone'] == 'Hand' and o['owner'] == raw['actor'])
    return {key: sorted(names) for key, names in sorted(roles.items()) if names}


def describe_position(raw, setup):
    """Group tactical structures independently of concrete role-card identities."""
    actor = raw['actor']
    creatures = [o for o in raw['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1]
    sides = [[o for o in creatures if (o['controller'] == raw['active']) == active] for active in (True, False)]
    ground_air = ('ground' if not any(o['keywords'] & 1 for o in creatures) else
                  'air' if all(o['keywords'] & 1 for o in creatures) else 'mixed')
    family = setup.tags.get('family', '')
    board_shape = f'{len(sides[0])}v{len(sides[1])}-{ground_air}'
    shape = setup.tags.get('structure', board_shape) if family != 'combat' else board_shape
    basics = ('Plains','Island','Swamp','Mountain','Forest')
    role_cards = sorted(n for deck in setup.decks for n in deck if n not in basics)
    structure = [family, raw['decision'], raw['step'], raw['active'] == actor,
                 [sorted((o['power'], o['toughness'], o['keywords']) for o in side) for side in sides]]
    def role(obj):
        return (obj['kinds'], obj['colors'], obj['power'], obj['toughness'], obj['keywords'])
    visible = raw['objects']
    if family in ('library_clock', 'hand_disruption', 'graveyard', 'bounce', 'expiring', 'symmetry'):
        # The same empty or sparsely populated battlefield can conceal distinct
        # *public* questions. Include the zone and opportunity the actor sees.
        nonlands = [o for o in visible if not o['kinds'] & 2]
        zone_roles = sorted((o['zone'], o['controller'] == actor, role(o)) for o in nonlands)
        structure.extend([shape, zone_roles, len(raw.get('exile_permissions', []))])
    if family == 'etb_removal':
        # A creature-free position can still offer an artifact, an enchantment, or a
        # friendly permanent. Distinguish those public structures across the splits.
        nonlands = sorted((o['controller'] == actor, role(o), o['tapped']) for o in visible
                          if o['zone'] == 'Battlefield' and not o['kinds'] & 2)
        structure.extend([shape, nonlands])
    if family in ('second_spell', 'spell_batching'):
        hand = sorted(role(o) for o in visible if o['zone'] == 'Hand' and o['owner'] == actor)
        structure.extend([raw['players'][int(actor[1])]['spells_cast_this_turn'], hand])
    if family == 'library_clock':
        structure.append([min(p['library_count'], 4) for p in
                          (raw['players'][int(actor[1])], raw['players'][1 - int(actor[1])])])
    if raw.get('library_choice') or raw.get('library_selection'):
        prompt = raw.get('library_choice') or raw['library_selection']
        structure.append([role(o) for o in prompt.get('remaining', [])])
    if family in ('land_sequencing', 'landfall', 'ramp', 'life_resource', 'mulligan', 'card_selection') or raw['decision'] in ('mulligan', 'bottom'):
        hand = sorted(role(o) for o in visible if o['owner'] == actor and o['zone'] == 'Hand')
        mana = sorted((o['name'] in basics, o['tapped']) for o in visible
                      if o['controller'] == actor and o['zone'] == 'Battlefield' and o['kinds'] & 2)
        structure.extend([hand, mana])
    info = dict(shape=shape, structure_group=digest(structure), card_group=digest(role_cards), roles=role_cards)
    if family in combo.FAMILIES:
        info.update(combo.diversity(setup))
    if 'card_pool_sha256' in setup.tags:
        info['decision_card_roles'] = decision_card_roles(raw, setup)
        if family in combo.FAMILIES:
            info['decision_card_roles']['package'] = [setup.tags[k] for k in ('engine', 'partner', 'vessel') if setup.tags.get(k)]
    if family == 'combat' and 'card_pool_sha256' in setup.tags:
        cards = [named_card(o['name']) for o in creatures if not o.get('token')]
        info['combat_creatures'] = [dict(name=c.name, power=c.power, toughness=c.toughness,
                                         abilities=sorted(c.combat_keywords)) for c in cards]
    return info


def partition_and_axis(structure_group, card_group):
    """Return the frozen split and the axis which reserved this position."""
    def bucket(group):
        n = int(group[:8], 16) % 100
        return 'test' if n < 5 else 'validation' if n < 10 else 'training'

    structure, cards = bucket(structure_group), bucket(card_group)
    if structure == cards:
        return structure, 'neither' if structure == 'training' else 'both'
    if structure == 'training':
        return cards, 'card_combination_only'
    if cards == 'training':
        return structure, 'structure_only'
    # Separate validation and test reservations cannot enter either split.
    return None, None


def partition_for(structure_group, card_group):
    return partition_and_axis(structure_group, card_group)[0]


def position_partition(meta, holdout=None):
    if 'package' in meta:
        return combo_partition(meta, holdout)
    part, axis = partition_and_axis(meta['structure_group'], meta['card_group'])
    if holdout is None:
        return part, axis
    return holdout.combine(part, axis, meta['roles'])


class RecordValidator:
    """Recompute native identity, holdout membership and relationships at admission."""

    def __init__(self, holdout=None):
        self.holdout = holdout
        self.parents = {}
        self.signatures = {}
        self.variants = set()
        self.counts = Counter()
        self.pool_hashes = set()
        self.base = None

    def check(self, record, setup, raw, solution):
        parent, family, part = record['parent_id'], record['family'], record['partition']
        variant = record['variant']
        decision = raw['decision'] if family == 'combat' else None
        if (family != setup.tags['family'] or
                parent != parent_id(family, record['generator_seed'], decision, setup)):
            raise ValueError('Native setup, generator seed, family or parent differs')
        self.pool_hashes.add(setup.tags.get('card_pool_sha256'))
        if 'card_pool_sha256' in setup.tags:
            if setup.tags['card_pool_sha256'] != standard_pool_provenance()['pool_sha256']:
                raise ValueError('Tactical Standard catalogue differs')
            validate_pool_cards(setup)
        meta = describe_position(raw, setup)
        expected_part, axis = position_partition(meta, self.holdout)
        if ((self.holdout is not None and record.get('holdout_axis') != axis)
                or (self.holdout is None and 'holdout_axis' in record)):
            raise ValueError('Card identity holdout axis differs from the verified native position')
        if canonical(meta) != canonical(record['diversity']) or part not in PARTITIONS or expected_part != part:
            raise ValueError('Replay disagrees with diversity or held-out partition assignment')
        sig = position_signature(raw)
        if sig != record['position_signature'] or self.signatures.setdefault(sig, parent) != parent:
            raise ValueError('Different or duplicated independent position signature')
        if self.parents.setdefault(parent, (family, part)) != (family, part) or (parent, variant) in self.variants:
            raise ValueError('Parent family, partition, or variant conflict')
        if variant == 'base':
            self.base = (parent, raw, solution)
            kind = 'base'
        else:
            if self.base is None or self.base[0] != parent:
                raise ValueError('Sibling must follow its independent base position')
            kind = classify_variant(variant, self.base[1], raw, self.base[2], solution)
        if record['pair_kind'] != kind:
            raise ValueError('Stored pair classification disagrees with fresh replay')
        self.variants.add((parent, variant))
        self.counts[family] += 1

    def check_size(self, manifest):
        if manifest.get('card_identity_holdout') != (self.holdout.receipt if self.holdout else None):
            raise ValueError('Card identity holdout receipt differs from verified records')
        pool = manifest.get('card_pool')
        if ((pool is not None and pool != standard_pool_provenance()) or
                self.pool_hashes != {pool['pool_sha256'] if pool else None}):
            raise ValueError('Manifest and generated positions use different card pools')
        if pool and any(manifest['runtime'][key] != pool[key] for key in ('revision', 'catalogue_sha256')):
            raise ValueError('Tactical Standard snapshot and replay runtime do not match')
        if (not self.counts or len(self.parents) != manifest['independent_parents'] or
                sum(self.counts.values()) != manifest['records']):
            raise ValueError('Dataset size differs from manifest')


def grade(family, game, raw, *, max_nodes, horizon, select_action=None, setup=None, runtime=None):
    default_menu = MENU_VERSION if family in combo.FAMILIES else 1
    version = setup.tags.get('tactical_menu_version', default_menu) if setup is not None else MENU_VERSION
    with menu_version(version):
        return _grade(family, game, raw, max_nodes=max_nodes, horizon=horizon,
                      select_action=select_action, setup=setup, runtime=runtime)


def _grade(family, game, raw, *, max_nodes, horizon, select_action, setup, runtime):
    if family in combo.FAMILIES:
        return combo.solve_combo(game, raw, setup, runtime, max_nodes=max_nodes, select_action=select_action)
    options = dict(max_nodes=max_nodes)
    if select_action is not None:
        options['select_action'] = select_action
    if family == 'etb_removal':
        from .tactical_etb_removal import solve_etb_removal
        return solve_etb_removal(game, raw, **options)
    if family in TURN_FAMILIES:
        return solve_turn_choice(family, game, raw, **options)
    if family in STACK_CHOICE_FAMILIES:
        return solve_stack_choice(family, game, raw, **options)
    if family in COMMITMENT_FAMILIES:
        return solve_commitment(game, raw, family, **options)
    if family in SELECTION_FAMILIES:
        if runtime is None:
            raise ValueError('The conditional draw evaluator requires its pinned runtime directory')
        return solve_selection(game, raw, family, runtime=runtime, setup=setup, **options)
    if family in EXCHANGE_FAMILIES:
        return solve_exchange(family, game, raw, **options)
    if family in OPENING_FAMILIES:
        return solve_opening(game, raw, family, setup=setup, select_action=select_action)
    if family in BOARD_FAMILIES:
        return solve_board_skill(family, game, raw, **options)
    if family in ZONE_FAMILIES:
        return solve_zone(game, raw, family, **options)
    if family == 'combat':
        return solve_combat(game, raw, max_nodes=max_nodes, horizon=horizon)
    if family in PLANNING_FAMILIES:
        return solve_planning(game, raw, family, **options)
    if family in RESOURCE_FAMILIES:
        return solve_resource(game, raw, family, **options)
    if family == 'protection':
        return solve_protection(game, raw, **options)
    if family in SPELL_FAMILIES:
        return solve_spell(game, raw, **options)
    raise ValueError(f'Unknown family {family}')


def build_setup(runtime, seed, family, decision, variant, combat_matchup=None, *, combo_package=None, combo_mechanism=None,
                combo_start='mixed', combo_deck_seed=None, combo_opponent_seed=None):
    if family in combo.FAMILIES:
        return combo.generate_combo(runtime, seed, family, variant=variant, package=combo_package,
                                    mechanism=combo_mechanism, opening=combo_start,
                                    deck_seed=combo_deck_seed, opponent_seed=combo_opponent_seed)
    if family == 'etb_removal':
        from .tactical_etb_removal import generate_etb_removal
        return generate_etb_removal(runtime, seed)
    if family in TURN_FAMILIES:
        return generate_turn_choice(runtime, seed, family)
    if family in STACK_CHOICE_FAMILIES:
        return generate_stack_choice(runtime, seed, family)
    if family in COMMITMENT_FAMILIES:
        return generate_commitment(runtime, seed, family)
    if family in SELECTION_FAMILIES:
        return generate_selection(runtime, seed, family)
    if family in EXCHANGE_FAMILIES:
        return generate_exchange(runtime, seed, family)
    if family in OPENING_FAMILIES:
        return generate_opening(runtime, seed, family)
    if family in BOARD_FAMILIES:
        return generate_board_skill(runtime, seed, family)
    if family in ZONE_FAMILIES:
        return generate_zone_setup(runtime, seed, family)
    if family == 'combat':
        return generate_combat(runtime, seed, decision=decision, variant=variant, matchup=combat_matchup)
    if family in PLANNING_FAMILIES:
        return generate_planning(runtime, seed, family)
    if family in RESOURCE_FAMILIES:
        return generate_resource_setup(runtime, seed, family)
    if family == 'protection':
        return generate_protection(runtime, seed)
    return generate_spell_setup(runtime, seed, family, variant=variant)


def generate_dataset(runtime, output, *, family='combat', seed=42, count=100, max_nodes=6000,
                     horizon='return_attack', variants=(), partition='all', max_attempts=None, combat_matchup=None,
                     holdout_card_seed=None, combo_mechanism=None, combo_start='mixed',
                     combo_deck_seed=None, combo_opponent_seed=None):
    """Publish a complete collection atomically at a fresh destination."""
    if family not in (*FAMILIES, 'all') or partition not in (*PARTITIONS, 'all'):
        raise ValueError('Unknown family or partition')
    if combat_matchup is not None and (family != 'combat' or combat_matchup not in MATCHUPS):
        raise ValueError('Choose a supported matchup with the combat family')
    from .tactical_combo_decks import MECHANISMS
    combo_configured = combo_start != 'mixed' or any(s is not None for s in (combo_mechanism, combo_deck_seed, combo_opponent_seed))
    if (combo_configured and family not in combo.FAMILIES
            or combo_start not in ('mixed', 'natural', 'conditioned') or combo_mechanism not in (*MECHANISMS, None)):
        raise ValueError('Choose a supported mechanism and opening for a combo routine')
    if count < 1 or max_nodes < 1 or (max_attempts is not None and max_attempts < 1):
        raise ValueError('Counts and search budget must be positive')
    if horizon not in ('return_attack','current_combat'):
        raise ValueError('Unknown combat horizon')
    if not set(variants) <= {'pressure','seat_swap'} or len(variants) != len(set(variants)):
        raise ValueError('Unknown or duplicated sibling variant')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    runtime_info = runtime_fingerprint(runtime)
    selected = FAMILIES if family == 'all' else (family,)
    combo_budget = (count * sum(f in combo.FAMILIES for f in selected) + len(selected) - 1) // len(selected)
    next_seed = random.Random(seed)
    stages, reasons, parts, cells, shapes, cards = (Counter() for _ in range(6))
    training_cells = Counter()
    audit = DiversityAudit()
    holdout = card_holdout(holdout_card_seed)
    if combo_deck_seed is not None:
        from .tactical_combo_decks import combo_groups, opponent
        pkg, shell = combo.pilot_build(random.Random(combo_deck_seed), combo_deck_seed, mechanism=combo_mechanism)
        if not combo.certified(runtime, pkg):
            raise ValueError('The fixed deck seed selects a package without a native payoff witness')
        enemy = opponent(random.Random(combo_opponent_seed or 0))[0]
        meta = combo_groups([shell.deck, enemy], 0, pkg)
        meta['roles'] = set(shell.deck) | (set(enemy) if combo_opponent_seed is not None else set())
        fixed_split, _ = combo_partition(meta, holdout)
        if fixed_split is None or partition not in ('all', fixed_split):
            raise ValueError(f'Fixed combo deck is incompatible with the requested split or card reservations ({fixed_split})')
    holdout_axes = Counter()
    signatures = {}
    parent_counts = defaultdict(int)
    records = 0
    parents = 0
    attempts = max_attempts or max(200, count * (150 if partition in ('validation','test') else 30))
    with TemporaryDirectory(prefix='.tactical-', dir=output.parent) as scratch:
        stage = Path(scratch)
        with (stage / 'puzzles.jsonl').open('w') as writer:
            for attempt in range(attempts):
                if parents == count:
                    break
                # Proposals do not consult test results. An unrestricted quarter of the
                # training pool is admitted independently of existing decision coverage.
                pool = selected
                if family == 'all' and partition == 'training' and attempt % 4:
                    least = min(parent_counts[f] for f in selected)
                    pool = tuple(f for f in selected if parent_counts[f] == least)
                name = next_seed.choice(pool)
                native_seed = next_seed.getrandbits(64)
                decision = next_seed.choice(('attackers','blockers')) if name == 'combat' else None
                stages[name + '/proposed'] += 1
                partition_name = None
                base_view = base_solution = None
                siblings = ('pressure',) if name == 'combo_threshold' and 'pressure' in variants else (
                    variants if name in ('combat', *SPELL_FAMILIES) else ())
                for variant in ('base', *siblings):
                    try:
                        setup = build_setup(runtime, native_seed, name, decision, variant, combat_matchup,
                                            combo_mechanism=combo_mechanism, combo_start=combo_start,
                                            combo_deck_seed=combo_deck_seed, combo_opponent_seed=combo_opponent_seed)
                        pin_card_pool(setup, runtime)
                        parent = parent_id(name, native_seed, decision, setup)
                        with replay_setup(runtime, setup) as (game, raw):
                            meta = describe_position(raw, setup)
                            sig = position_signature(raw)
                            candidate_partition, axis = position_partition(meta, holdout)
                            if variant == 'base':
                                stages[name + '/reached'] += 1
                                shapes[f"{name}/{meta['shape']}/reached"] += 1
                                partition_name = candidate_partition
                            if (partition_name is None or candidate_partition != partition_name or
                                    (partition != 'all' and partition != partition_name)):
                                raise SetupRejected('reserved partition')
                            if sig in signatures and signatures[sig] != parent:
                                raise SetupRejected('duplicate parent position')
                            if variant == 'base' and combo_deck_seed is None and audit.combo_package_full(partition_name, meta, combo_budget,
                                                                              focused=combo_mechanism is not None):
                                raise SetupRejected('training package cap')
                            solution = grade(name, game, raw, max_nodes=max_nodes, horizon=horizon, setup=setup, runtime=runtime)
                            if solution['status'] != 'verified':
                                raise SetupRejected(solution['reason'])
                            if not solution['labels']:
                                raise SetupRejected('no informative strategic labels')
                    except SetupRejected as error:
                        reasons[f'{name}/{variant}/{error}'] += 1
                        if variant == 'base':
                            break
                        continue
                    categories = set(solution['categories'])
                    if variant == 'base':
                        stages[name + '/verified'] += 1
                        cells_here = sorted(f"{name}/{solution['decision']}/{meta['shape']}/{k}" for k in categories)
                        # Retain common decisions, but throttle repeated examples from already
                        # well-represented cells. Locked partitions have no adaptive filtering.
                        if partition_name == 'training' and training_cells and cells_here and attempt % 4:
                            average = sum(training_cells.values()) / len(training_cells)
                            freq = min(training_cells[c] for c in cells_here)
                            if freq > average and random.Random(parent).random() > (average + 1) / (freq + 1):
                                reasons[name + '/base/coverage sampling'] += 1
                                break
                        if partition_name == 'training' and attempt % 4:
                            chance = audit.training_acceptance(name, meta['decision_card_roles'])
                            if random.Random('cards-' + parent).random() > chance:
                                reasons[name + '/base/card prevalence sampling'] += 1
                                break
                        if partition_name == 'training':
                            training_cells.update(cells_here)
                        cells.update(cells_here)
                        stages[name + '/included'] += 1
                        shapes[f"{name}/{meta['shape']}/included"] += 1
                        cards.update(f'{name}/{card}' for card in set(meta['roles']))
                        parents += 1
                        parent_counts[name] += 1
                        parts[partition_name] += 1
                        base_view, base_solution = raw, solution
                        pair_kind = 'base'
                    else:
                        try:
                            pair_kind = classify_variant(variant, base_view, raw, base_solution, solution)
                        except SetupRejected as error:
                            reasons[f'{name}/{variant}/{error}'] += 1
                            continue
                    signatures[sig] = parent
                    row = dict(family=name, parent_id=parent, generator_seed=native_seed,
                               variant=variant, pair_kind=pair_kind, partition=partition_name,
                               position_signature=sig, diversity=meta, setup=setup.to_dict(), solution=solution)
                    if holdout is not None:
                        row['holdout_axis'] = axis
                        if variant == 'base':
                            holdout_axes[f'{partition_name}/{axis}'] += 1
                    audit.add(row)
                    writer.write(canonical(row) + '\n')
                    records += 1
        if parents != count:
            raise ValueError(f'Generated {parents}/{count} independent parents in {attempts} attempts: {reasons.most_common(8)}')
        coverage = dict(stages=stages, rejection_reasons=reasons, independent_parents_by_partition=parts,
                        strategic_answer_by_structure=cells, training_answer_by_structure=training_cells,
                        structure_counts=shapes, card_parent_counts=cards, diversity=audit.report())
        if holdout is not None:
            coverage['parents_by_holdout_axis'] = holdout_axes
        (stage / 'coverage.json').write_text(json.dumps(coverage, indent=2, sort_keys=True) + '\n')
        manifest = dict(version=VERSION, runtime=runtime_info, seed=seed, family=family, independent_parents=parents,
                        records=records, records_file='puzzles.jsonl', records_sha256=file_hash(stage/'puzzles.jsonl'),
                        coverage_sha256=file_hash(stage/'coverage.json'), solver=dict(max_nodes=max_nodes,horizon=horizon),
                        variants=list(variants), partition=partition, combat_matchup=combat_matchup,
                        card_pool=standard_pool_provenance())
        if family in combo.FAMILIES:
            manifest['combo_sampling'] = dict(mechanism=combo_mechanism, opening=combo_start,
                                              deck_seed=combo_deck_seed, opponent_seed=combo_opponent_seed)
        if holdout is not None:
            manifest['card_identity_holdout'] = holdout.receipt
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        # mkdir is an exclusive claim even when two generators finish concurrently.
        output.mkdir()
        for filename in ('puzzles.jsonl','coverage.json','manifest.json'):
            (stage / filename).replace(output / filename)
    return manifest
