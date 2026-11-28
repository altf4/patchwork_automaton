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

    def add(self, structure, combination, roles, answers, actor, starter):
        self.parents += 1
        self.roles.update(roles)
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

    def report(self):
        top = sorted(self.roles.items(), key=lambda pair: (-pair[1], pair[0]))[:_TOP_CARDS]
        return dict(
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


class DiversityAudit:
    """Feed admitted JSONL records to add(); only independent base parents count."""

    def __init__(self):
        self._owners = {}
        self._cells = defaultdict(_Cell)
        self._families = defaultdict(_Cell)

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
        observation = (meta['structure_group'], meta['card_group'], roles, answers, actor, starter)
        self._owners[parent] = family, part
        self._cells[family, part].add(*observation)
        self._families[family].add(*observation)

    def report(self):
        return dict(
            independent_parents=len(self._owners),
            top_role_cards_limit=_TOP_CARDS,
            families={
                family: dict(
                    all_partitions=cell.report(),
                    by_partition={part: self._cells[family, part].report() for part in _PARTITIONS},
                )
                for family, cell in sorted(self._families.items())},
        )
