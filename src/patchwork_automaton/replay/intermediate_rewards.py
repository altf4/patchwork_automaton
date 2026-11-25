"""Actor-private Hartford shaping annotations for the learner's PPO records."""
from dataclasses import replace
import math

from ..neural.rollout_records import TrajectoryWriter

POTENTIAL_SCALE = 0.20
DECK_ARCHETYPES = {
    'izzet-prowess': 'aggro', 'mono-green-landfall': 'aggro',
    'mardu-discard': 'aggro', 'bw-lifegain': 'aggro',
    'izzet-spellementals': 'tempo', 'dimir-midrange': 'midrange',
    'four-color-control': 'control', 'jeskai-artifacts': 'control',
    'jund-sacrifice': 'combo', 'bant-airbending': 'combo',
}


class IntermediateTrajectoryWriter(TrajectoryWriter):
    """Score only the learner's observations. Never alter the policy input arrays."""

    def __init__(self, path, deck, seat, arm):
        if deck not in DECK_ARCHETYPES or seat not in (0, 1) or arm not in ('archetype', 'control'):
            raise ValueError('Invalid Hartford reward deck, learner seat or arm')
        self.deck, self.viewer, self.arm = deck, f'P{seat}', arm
        self.tracker = None
        if arm == 'archetype' and deck in ('dimir-midrange', 'bant-airbending', 'izzet-spellementals'):
            from .reward_engines import EngineRewardTracker
            self.tracker = EngineRewardTracker(deck)
        self.raw = None
        self.score = self.opening = self.previous = None
        self.changes = 0
        self.max_shift = 0.
        super().__init__(path)

    def observe_frame(self, raw):
        if raw['viewer'] != self.viewer:
            raise ValueError('Reward observation is for another seat')
        self.raw = raw
        self.score = self.tracker.observe(raw) if self.tracker else None

    def write(self, sample):
        if self.raw is None or self.raw['actor'] != self.viewer:
            raise ValueError('Reward sample needs a decision by the observed learner')
        if self.score is None:
            if self.arm == 'control':
                self.score = 0.
            elif DECK_ARCHETYPES[self.deck] == 'aggro' or self.deck == 'four-color-control':
                from .reward_combat import combat_potential
                self.score = combat_potential(self.deck, self.raw)
            else:
                from .reward_engines import engines_potential
                self.score = engines_potential(self.deck, self.raw)
        if not math.isfinite(self.score) or not 0. <= self.score <= 1.:
            raise ValueError(f'Invalid normalized reward potential for {self.deck}: {self.score}')
        if self.opening is None:
            self.opening = self.score
        potential = POTENTIAL_SCALE * (self.score - self.opening)
        if self.previous is not None and self.previous != potential:
            self.changes += 1
        self.previous = potential
        self.max_shift = max(self.max_shift, abs(potential))
        arrays = dict(sample.arrays, _reward_potential=potential, _reward_revision=self.raw['revision'])
        super().write(replace(sample, arrays=arrays))

    def diagnostics(self):
        return dict(arm=self.arm, deck=self.deck, samples=self.count,
                    changes=self.changes, max_absolute_potential=self.max_shift)
