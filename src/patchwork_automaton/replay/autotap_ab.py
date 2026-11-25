"""Focal-player, frozen-policy telemetry and native automatic mana payment."""
from collections import Counter
import json
import os
from pathlib import Path

STATUSES = ('completed', 'paid', 'needs_decision', 'insufficient_supported_mana')


def arm():
    value = os.environ.get('AUTOTAP_ARM', 'on')
    if value not in ('off', 'on'):
        raise ValueError('AUTOTAP_ARM must be off or on')
    return value


def select_schedule(reference):
    schedule_file = os.environ.get('AUTOTAP_SCHEDULE_FILE')
    if schedule_file is None:
        return reference
    rows = json.loads(Path(schedule_file).read_bytes())
    original = {r['index']: r for r in reference}
    if not rows or len({r['index'] for r in rows}) != len(rows):
        raise ValueError('Expected a nonempty schedule with distinct game identities')
    if any(original.get(r['index']) != r for r in rows):
        raise ValueError('Schedule contains a row outside the reference evaluation')
    return rows


class GameMetrics:
    def __init__(self, learner_seat):
        self.player = f'P{learner_seat}'
        self.seat = learner_seat
        self.arm = arm()
        self.eligible = set()
        self.parents = {}
        self.failed = set()
        self.cast_turn = None
        self.reached_turn = None
        self.turn_counts = [0, 0]
        self.report = dict(arm=self.arm, casts_by_seat=[0, 0], turns_by_active_seat=[0, 0],
                           learner_failed_attempts=0, learner_root_failures=0,
                           learner_child_failures=0, learner_unclassified_failures=0,
                           learner_root_attempts_observed=0, helper_eligible_attempts=0,
                           helper_status=dict.fromkeys(STATUSES, 0), helper_requests=0, helper_primitives=0,
                           learner_inference_requests=0, last_observed_revision=None)

    def observe(self, raw, inference_requests):
        turn = raw['turn']
        totals = [p['spells_cast_this_turn'] for p in raw['players']]
        if turn != self.cast_turn:
            self.cast_turn = turn
            self.turn_counts = [0, 0]
        changed = False
        for i in range(2):
            delta = totals[i] - self.turn_counts[i]
            if delta < 0:
                raise RuntimeError('Within-turn spells_cast_this_turn decreased')
            self.report['casts_by_seat'][i] += delta
            changed |= bool(delta)
        self.turn_counts = totals
        if turn > 0 and raw['step'] != 'Pregame' and turn != self.reached_turn:
            self.report['turns_by_active_seat'][int(raw['active'][1])] += 1
            self.reached_turn = turn

        attempt = raw.get('attempt')
        if attempt and attempt['player'] == self.player:
            identity = attempt['attempt_id']
            if identity not in self.parents:
                self.parents[identity] = attempt['parent_attempt_id']
                if attempt['parent_attempt_id'] is None:
                    self.report['learner_root_attempts_observed'] += 1
        receipt = raw.get('last_attempt_outcome')
        if receipt and receipt['player'] == self.player and receipt['outcome'] == 'failed':
            identity = receipt['attempt_id']
            if identity not in self.failed:
                self.failed.add(identity)
                self.report['learner_failed_attempts'] += 1
                field = ('learner_unclassified_failures' if identity not in self.parents else
                         'learner_root_failures' if self.parents[identity] is None else 'learner_child_failures')
                self.report[field] += 1
                changed = True
        self.report['last_observed_revision'] = raw['revision']
        self.report['learner_inference_requests'] = inference_requests
        return changed

    def assist(self, match, raw, remaining):
        attempt = raw.get('attempt')
        if not (attempt and raw['actor'] == self.player and raw['viewer'] == self.player
                and attempt['player'] == self.player and attempt.get('context') is not None
                and attempt.get('locked_cost') is not None and attempt['stage'] in ('generate_mana', 'pay_costs')):
            return ()
        identity = attempt['attempt_id']
        if identity in self.eligible:
            return ()
        self.eligible.add(identity)
        self.report['helper_eligible_attempts'] += 1
        if self.arm == 'off':
            return ()
        # A preview very near the primitive decision limit allows a strict
        # cutoff even when an atomic payment would cross the limit.
        if remaining < 64:
            plan = match.native_game.plan_mana_payment(raw)
            if len(plan['actions']) > remaining:
                current = raw
                for action in plan['actions'][:remaining]:
                    current = match.native_game.act(current, action)
                match._after_action(current, self.player, raw['revision'])
                self.report['helper_requests'] += 1
                self.report['helper_primitives'] += remaining
                self.report['helper_capped_plans'] = self.report.get('helper_capped_plans', 0) + 1
                return plan['actions'][:remaining]
        result = match.native_game.auto_pay_mana(raw)
        applied = result['auto_tap']
        status = applied['status']
        actions = applied['actions']
        after = result['observation']
        if (status not in STATUSES or (status in ('paid', 'completed')) != bool(actions)
                or after['revision'] - raw['revision'] != len(actions) or len(actions) > remaining):
            raise RuntimeError('Invalid auto-payment report, revision or primitive budget')
        self.report['helper_requests'] += 1
        self.report['helper_status'][status] += 1
        self.report['helper_primitives'] += len(actions)
        if actions:
            match._after_action(after, self.player, raw['revision'])
        return actions
