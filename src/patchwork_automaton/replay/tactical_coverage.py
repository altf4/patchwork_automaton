"""Summarize independent, included tactical positions without retaining native game traces."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .tactical_setup import BASIC_LANDS

_PARTITIONS = ('training', 'validation', 'test')
_BASIC_NAMES = BASIC_LANDS | {'Wastes'} | {f'Snow-Covered {name}' for name in BASIC_LANDS | {'Wastes'}}
_TOP_CARDS = 10


@dataclass
class _Answers:
    parents: int = 0
    structures: set = field(default_factory=set)
    combinations: set = field(default_factory=set)


def _record_answers(observed, key, answers):
    # None marks multiple different answer sets in separate base parents.
    if observed.setdefault(key, answers) != answers:
        observed[key] = None


@dataclass
class _CreatureGroup:
    parents: int = 0
    cards: set = field(default_factory=set)

    def add(self, cards):
        self.parents += 1
        self.cards.update(cards)

    def report(self):
        return dict(independent_parents=self.parents, distinct_creatures=len(self.cards))


class _CombatCreatures:
    """Count printed characteristics of creature cards actually on verified boards."""

    def __init__(self):
        self.parents = 0
        self.cards = Counter()
        self.stat_lines = defaultdict(_CreatureGroup)
        self.abilities = defaultdict(_CreatureGroup)
        self.ability_sets = set()
        self.profiles = set()
        self.without_abilities = _CreatureGroup()

    def add(self, creatures):
        # A parent gets at most one occurrence per card, stat line, or ability.
        # Two different 2/2 flyers still count as two cards in each group.
        self.parents += 1
        names = set()
        by_stats = defaultdict(set)
        by_ability = defaultdict(set)
        without = set()
        for creature in creatures:
            name = creature['name']
            stats = creature['power'], creature['toughness']
            abilities = frozenset(creature['abilities'])
            names.add(name)
            by_stats[stats].add(name)
            self.ability_sets.add(abilities)
            self.profiles.add((stats, abilities))
            if not abilities:
                without.add(name)
            for ability in abilities:
                by_ability[ability].add(name)
        self.cards.update(names)
        for stats, cards in by_stats.items():
            self.stat_lines[stats].add(cards)
        for ability, cards in by_ability.items():
            self.abilities[ability].add(cards)
        if without:
            self.without_abilities.add(without)

    def report(self):
        # Inverse Simpson concentration discounts identities that appear rarely
        # in a corpus dominated by the same handful of cards.
        total = sum(self.cards.values())
        squares = sum(n * n for n in self.cards.values())
        return dict(
            independent_parents=self.parents,
            distinct_creatures=len(self.cards),
            effective_creature_count=total ** 2 / squares if total else 0.,
            creatures_in_one_parent=sum(n == 1 for n in self.cards.values()),
            distinct_stat_lines=len(self.stat_lines),
            distinct_abilities=len(self.abilities),
            distinct_ability_combinations=len(self.ability_sets),
            distinct_stat_and_ability_combinations=len(self.profiles),
            by_printed_stats={f'{power}/{toughness}': group.report()
                              for (power, toughness), group in sorted(self.stat_lines.items())},
            by_ability={ability: group.report() for ability, group in sorted(self.abilities.items())},
            without_listed_abilities=self.without_abilities.report(),
        )


def count_role_cards(counts_by_role, card_roles):
    for key, names in card_roles.items():
        counts_by_role[key].update(set(names) - _BASIC_NAMES)


def training_acceptance(counts_by_role, card_roles):
    """Throttle overrepresented decisions where alternate role cards exist."""
    chances = [1.]
    for role, names in card_roles.items():
        counts = counts_by_role.get(role)
        names = set(names) - _BASIC_NAMES
        if not counts or not names or len(counts) < 2:
            continue
        prevalence = min(counts[n] for n in names)
        average = sum(counts.values()) / len(counts)
        chances.append((1 + average) / (1 + prevalence))
    return min(chances)



class _Cell:
    def __init__(self):
        self.parents = 0
        self.roles = Counter()
        self.actors = Counter()
        self.starters = Counter()
        self.actor_started = 0
        self.structure_answers = {}
        self.combination_answers = {}
        self.by_answer = defaultdict(_Answers)
        self.combat_creatures = None
        self.role_counts = defaultdict(Counter)

    def add(self, structure, combination, roles, answers, actor, starter, combat_creatures, card_roles):
        self.parents += 1
        self.roles.update(roles)
        count_role_cards(self.role_counts, card_roles)
        self.actors[actor] += 1
        self.starters[starter] += 1
        self.actor_started += actor == starter
        _record_answers(self.structure_answers, structure, answers)
        _record_answers(self.combination_answers, combination, answers)
        for answer in answers:
            counts = self.by_answer[answer]
            counts.parents += 1
            counts.structures.add(structure)
            counts.combinations.add(combination)
        if combat_creatures is not None:
            if self.combat_creatures is None:
                self.combat_creatures = _CombatCreatures()
            self.combat_creatures.add(combat_creatures)

    def report(self):
        top = sorted(self.roles.items(), key=lambda pair: (-pair[1], pair[0]))[:_TOP_CARDS]
        result = dict(
            independent_parents=self.parents,
            distinct_structures=len(self.structure_answers),
            distinct_card_combinations=len(self.combination_answers),
            distinct_role_cards=len(self.roles),
            most_frequent_role_cards=[
                dict(card=card, parents=n, parent_fraction=n / self.parents) for card, n in top],
            actor_seats={seat: self.actors[seat] for seat in ('P0', 'P1')},
            starting_seats={seat: self.starters[seat] for seat in ('P0', 'P1')},
            actor_was_starting_player=self.actor_started,
            structures_with_multiple_answer_sets=sum(a is None for a in self.structure_answers.values()),
            card_combinations_with_multiple_answer_sets=sum(a is None for a in self.combination_answers.values()),
            by_accepted_answer={
                answer: dict(parents=counts.parents, distinct_structures=len(counts.structures),
                             distinct_card_combinations=len(counts.combinations))
                for answer, counts in sorted(self.by_answer.items())},
        )
        if self.role_counts:
            result['decision_card_roles'] = {
                key: dict(distinct_cards=len(counts),
                          most_frequent=[dict(card=name, parents=n, parent_fraction=n / self.parents)
                                         for name, n in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:_TOP_CARDS]])
                for key, counts in sorted(self.role_counts.items()) if counts}
        if self.combat_creatures is not None:
            result['combat_creatures'] = self.combat_creatures.report()
        return result


class DiversityAudit:
    """Feed admitted JSONL records to add(); only independent base parents count."""

    def __init__(self):
        self._owners = {}
        self._cells = defaultdict(_Cell)
        self._families = defaultdict(_Cell)
        self._combos = defaultdict(lambda: defaultdict(Counter))
        self._etb_choices = defaultdict(lambda: defaultdict(Counter))

    def add(self, row):
        if row['variant'] != 'base':
            return
        parent, family, part = row['parent_id'], row['family'], row['partition']
        if part not in _PARTITIONS:
            raise ValueError(f'Unknown tactical partition {part!r}')
        owner = self._owners.get(parent)
        if owner is not None:
            if owner != (family, part):
                raise ValueError('One tactical parent was included in multiple families or partitions')
            return

        solution, meta = row['solution'], row['diversity']
        actor, starter = solution['actor'], row['setup']['starting_player']
        if actor not in ('P0', 'P1') or starter not in ('P0', 'P1'):
            raise ValueError('Tactical diversity requires the native actor and starting seat')
        if solution['status'] != 'verified':
            raise ValueError('Only verified base parents count toward tactical diversity')
        answers = frozenset(solution['categories'])
        roles = set(meta['roles']) - _BASIC_NAMES
        creatures = meta.get('combat_creatures') if family == 'combat' else None
        observation = (meta['structure_group'], meta['card_group'], roles, answers, actor, starter, creatures,
                       meta.get('decision_card_roles', {}))
        self._owners[parent] = family, part
        self._cells[family, part].add(*observation)
        self._families[family].add(*observation)
        if family == 'etb_removal':
            source = row['setup']['tags']['source']
            choices = sorted({action['kind'] for action in solution['accepted_actions']})
            self._etb_choices[part][source][' + '.join(choices)] += 1
        if 'package' in meta:
            cell = self._combos[part]
            for key in ('mechanism', 'package', 'deck', 'build_group', 'opponent'):
                cell[key][meta[key]] += 1
            for key in ('shell', 'opening', 'engine'):
                cell[key][row['setup']['tags'][key]] += 1

    def combo_package_full(self, part, meta, training_budget, *, focused=False):
        if part != 'training' or 'package' not in meta:
            return False
        if focused:
            # Some targeted mechanisms have only a handful of actual packages.
            from .tactical_combo_decks import packages
            size = sum(p.mechanism == meta['mechanism'] and int(p.key[:8], 16) % 5 != 0 for p in packages())
            limit = max(2, (2 * training_budget + size - 1) // max(1, size))
        else:
            limit = max(2, (training_budget + 9) // 10)
        return self._combos[part]['package'][meta['package']] >= limit

    def training_combo_packages(self):
        return self._combos.get('training', {}).get('package', {})

    def training_acceptance(self, family, card_roles):
        return training_acceptance(self._cells[family, 'training'].role_counts, card_roles)

    def _partition_report(self, family, part):
        cell = self._cells[family, part]
        result = cell.report()
        training = self._cells[family, 'training']
        if part != 'training' and training.parents and cell.parents:
            result['distinct_cards_absent_from_training'] = len(cell.roles.keys() - training.roles.keys())
            for role, stats in result.get('decision_card_roles', {}).items():
                stats['distinct_cards_absent_from_training_role'] = len(
                    cell.role_counts[role].keys() - training.role_counts[role].keys())
        return result

    def report(self):
        result = dict(
            independent_parents=len(self._owners),
            top_role_cards_limit=_TOP_CARDS,
            families={
                family: dict(
                    all_partitions=cell.report(),
                    by_partition={part: self._partition_report(family, part) for part in _PARTITIONS},
                )
                for family, cell in sorted(self._families.items())},
        )
        if self._etb_choices:
            result['etb_root_choices_by_source'] = self._etb_choices
        if self._combos:
            train = self._combos['training']
            result['combo'] = {
                part: dict(independent_starts=sum(cell['package'].values()),
                           verified_packages=len(cell['package']), distinct_engine_cards=len(cell['engine']),
                           distinct_pilot_decks=len(cell['deck']),
                           build_groups=len(cell['build_group']), opponent_decks=len(cell['opponent']),
                           most_starts_from_one_package=max(cell['package'].values(), default=0),
                           effective_packages=(sum(cell['package'].values()) ** 2 / sum(n*n for n in cell['package'].values())
                                               if cell['package'] else 0.),
                           packages_seen_in_training=len(cell['package'].keys() & train['package'].keys()),
                           engine_cards_seen_in_training=len(cell['engine'].keys() & train['engine'].keys()),
                           mechanisms=dict(cell['mechanism']), shells=dict(cell['shell']), openings=dict(cell['opening']))
                for part, cell in self._combos.items()}
        return result
