"""Track committed schema-227 backups on the owning player's private view."""
from dataclasses import dataclass, field

from ..backends.rustmage import _plain
from .backup_failure_records import attributable_option
from .combat_declarations import DECLARATIONS, PICKS
from .runtime_227 import RUNTIME_SCHEMA
from .staged_priority import _SPECIAL_ATTEMPTS, _UNNUMBERED_ABILITIES


ABORTS = {'AbortAttackPayment': 'attack', 'AbortBlockPayment': 'block',
          'AbortRoomUnlock': 'special_action', 'AbortFaceUpPayment': 'special_action'}
OUTSIDE = {'CancelOutsideCard': 'outside_game_choice', 'CancelOutsideSourcePlay': 'outside_source_play'}
MANA_ACTIONS = {'TapMana', 'TapGrantedMana', 'ActivateMana', 'ActivateInheritedMana',
                'AnnounceMana', 'AnnounceGrantedMana', 'AnnounceGrantedManaTemplate'}
RECOVERY = {'ChooseManaRollback', 'Concede'}
PAYMENT_GROUPS = {
    'additional_cost': ('ChooseAdditionalCost', 'ChooseAdditionalLife', 'ChooseCreatureCounterCost', 'FinishAdditionalCostGroup'),
    'evidence': ('ChooseEvidence', 'FinishEvidence'),
    'forage': ('ChooseForage',), 'teamwork_payment': ('ChooseTeammate', 'FinishTeamwork'),
    'conspire_payment': ('ChooseConspireObject',), 'crew': ('ChooseCrewer', 'FinishCrew'),
    'saddle': ('ChooseSaddler', 'FinishSaddle'),
    'mana': ('ChooseImproviser', 'ChooseDelver', 'ChooseWaterbender', 'ChooseCreatureTapPayment', 'ChooseConvoker'),
}
MANA_DECISIONS = {'pay_costs', 'convoke', 'improvise', 'delve', 'waterbend', 'creature_tap_payment'}


def counters():
    return dict(events=0, attributed=0, by_family={}, by_cause={}, attributed_by_family={})


def card(action):
    ref = action.get('source', action.get('card', action.get('object')))
    return ref.get('card') if isinstance(ref, dict) else ref


def family(action, receipt):
    kind = action['kind']
    if kind == 'FinishAttackers':
        return 'attack'
    if kind == 'FinishBlockers':
        return 'block'
    if kind in _SPECIAL_ATTEMPTS:
        return 'special_action'
    if (receipt.get('ability') is not None or kind in _UNNUMBERED_ABILITIES or 'ability' in action
            or kind.startswith(('Activate', 'BeginActivate', 'AnnounceActivate')) or kind in MANA_ACTIONS):
        return 'ability'
    if kind.startswith(('Announce', 'Cast', 'BeginCast', 'PlayGraveyard', 'PlaySourceGraveyard')):
        return 'spell'
    # A missed origin is not proof that a source without a numbered ability was a spell.
    return 'unknown'


@dataclass
class Decision:
    info: dict
    snapshot: object = None
    selectable: bool = False
    effect: bool = False

    @property
    def rev(self):
        return self.info['revision']


@dataclass
class Branch:
    id: int | None
    parent: int | None
    family: str
    steps: list = field(default_factory=list)
    children: list = field(default_factory=list)
    resets: dict = field(default_factory=dict)
    recovery: list = field(default_factory=list)
    abort: Decision | None = None
    kept_events: list = field(default_factory=list)

    def revisions(self):
        return {s.rev for s in self.steps} | {r for _, rs in self.children for r in rs}


def _library_changed(before, after):
    # Observable evidence only; hidden RNG/shuffle history is never inferred.
    return (before.get('attempt_draws') != after.get('attempt_draws')
            or before.get('last_library_reveal') != after.get('last_library_reveal')
            or before.get('last_target_library_move') != after.get('last_target_library_move')
            or any(a.get('library_count') != b.get('library_count')
                   for a, b in zip(before.get('players', ()), after.get('players', ()))))


class BackupTracker:
    def __init__(self, game, seat, recorder=None, *, keep_menus=False):
        self.seat = seat
        self.player = f'P{seat}'
        self.recorder = recorder
        self.keep_menus = keep_menus or recorder is not None
        self.stats = counters()
        self.frames = {}
        self.finished = set()
        self.drafts = {}
        self.outside = {}
        self.selections = []
        self.cleanup = None
        self.last_policy_decision = None

    def selected(self, raw, choices, index, record, encoder, *, factored=False):
        """Each genuine scored factor, using the exact menu visible to the actor."""
        if self.selections and self.selections[0][0] != raw['revision']:
            self.selections.clear()
        if self.keep_menus or factored:
            choices = [(response, _plain(a)) for response, a in choices]
        menu = [a for _, a in choices]
        eligible = attributable_option(menu, index)
        snapshot = self.recorder.snapshot(raw, choices, index, record, encoder) if self.recorder and eligible else None
        if self.recorder and eligible and snapshot is None:
            raise ValueError('Backup recorder rejected an attributable menu')
        self.selections.append((raw['revision'], menu, int(index), snapshot, eligible, factored))

    def _decision(self, before, action, requested, forced):
        factors, self.selections = self.selections, []
        choices, snapshot, sampled, option = 0, None, False, None
        details = []
        actual_menu = None
        if before['actor'] == self.player and not forced:
            options = [f for f in factors if f[0] == before['revision']]
            if options:
                for _, menu, idx, _, _, factored in options:
                    if factored:
                        details.append(dict(options=menu,index=idx))
                pick = next((o for o in reversed(options) if o[4]), options[-1])
                _, menu, index, snapshot, sampled, factored = pick
                option = _plain(menu[index])
                if not factored and option != requested:
                    raise ValueError('Executed option differs from original scored decision')
                choices = len(menu)
                if self.keep_menus:
                    actual_menu = menu
            else:
                choices = 1
        attempt = before.get('attempt') or {}
        info = dict(revision=before['revision'], actor=before['actor'], decision=before['decision'],
                        stage=attempt.get('stage'), attempt_id=attempt.get('attempt_id'),
                        action=action, requested=requested, selected_option=option, factors=details, choices=choices,
                        options=actual_menu,
                        forced=forced or choices == 1)
        self.last_policy_decision = info
        return Decision(info,snapshot,sampled)

    def _emit(self, events, kind, cause, branch, steps, before, action, after, forced,
              *, selected=None, attribution=None, receipt=None, witness=None, retained=(), uncertain=(), abandoned=None):
        recovery = [r for r, _ in branch.recovery]
        retained = set(retained)
        uncertain = set(uncertain) - retained
        abandoned = ({s.rev for s in steps} if abandoned is None else set(abandoned)) - retained - uncertain
        if selected is None:
            attribution = None
        event = dict(family=branch.family, kind=kind, reason=cause, actor=self.player,
                     attempt_id=branch.id, parent_attempt_id=branch.parent, native_outcome=receipt,
                     native_reason=(receipt or {}).get('reason'), prefix=[s.info for s in steps],
                     attempt_origin=(branch.steps[0].info if branch.steps else None),
                     origin_action=steps[0].info['action'] if steps else None,
                     recovery_action=action, requested_action=selected.info['requested'] if selected else None,
                     attribution=attribution, causal_revision=selected.rev if selected else None,
                     classification='failed_branch_choice' if selected else 'unattributed',
                     attribution_explanation='sampled decision in this backed-up execution' if selected else
                        'no attributable selectable learner decision in this branch',
                     recovery_revisions=recovery, committed_revision=after['revision'],
                     abandoned_revisions=sorted(abandoned), retained_revisions=sorted(retained),
                     uncertain_revisions=sorted(uncertain), retained_or_irreversible=bool(retained or uncertain),
                     recovery_events=[m for _, m in branch.recovery], **(witness or {}))
        if selected and selected.info['action']['kind'] in {*ABORTS, *OUTSIDE, 'CancelAttackDeclaration',
                                                             'CancelBlockDeclaration', 'ResetCostSelection'}:
            event['selected_recovery_revision'] = selected.rev
        if self.recorder:
            emitted = self.recorder.record_backup(family=branch.family, cause=cause, before=before, after=after,
                            action=action, forced=forced, selection=selected.snapshot if selected else None,
                            attribution=attribution, evidence=event)
            if bool(emitted) != bool(selected):
                raise ValueError('Recorder and runtime disagree on attribution')
        self.stats['events'] += 1
        self.stats['attributed'] += int(selected is not None)
        for key, value in [('by_family', branch.family), ('by_cause', cause),
                          *([('attributed_by_family', branch.family)] if selected else [])]:
            counts = self.stats[key]
            counts[value] = counts.get(value, 0) + 1
        events.append(event)

    @staticmethod
    def _choice(steps):
        return next((s for s in reversed(steps) if s.selectable and s.info['stage'] != 'recover'
                     and s.info['requested']['kind'] not in RECOVERY), None)

    @staticmethod
    def _restore_witness(before, after):
        return dict(before_revision=before['revision'], after_revision=after['revision'],
                    before_decision=before['decision'], after_decision=after['decision'],
                    before_attempt_id=(before.get('attempt') or {}).get('attempt_id'),
                    after_attempt_id=(after.get('attempt') or {}).get('attempt_id'))

    def _attempt_event(self, events, branch, before, action, after, forced, receipt):
        # Nested completed abilities and direct mana activations are native mana events.
        # Match each displayed rollback source in execution order. Some effects (including
        # invisible library changes) cannot be identified from the public receipt.
        candidates = [(card(s.info['action']), {s.rev}) for s in branch.steps
                      if s.info['action']['kind'] in MANA_ACTIONS and s.rev + 1 != branch.id]
        candidates += branch.children
        candidates.sort(key=lambda item: min(item[1]))
        retained, uncertain = set(), {s.rev for s in branch.steps if s.effect}
        used = set()
        for revision, item in branch.recovery:
            source = card(item)
            matched = next(((i, rs) for i, (ref, rs) in enumerate(candidates) if ref == source and i not in used), None)
            if matched:
                i, rs = matched
                used.add(i)
                if item['keep']:
                    retained.update(rs)
                    branch.kept_events.append((source, rs))
        for i, (_, rs) in enumerate(candidates):
            if i not in used:
                # Automatic retention/reversal without an exposed event has no proof of ownership.
                uncertain.update(rs)
        available = [s for s in branch.steps if s.rev not in retained and s.rev not in uncertain]
        # Submit itself is often merely the only way out once a failure is witnessed.
        # An optional selectable close/route action can still be supervised even if
        # another execution of the same card would have succeeded.
        chosen=self._choice([s for s in available if s.info['action']['kind']!='SubmitAttempt'])
        chosen=chosen or self._choice(available)
        attribution = ('attempt_start' if chosen and chosen is branch.steps[0] else
                       'payment_choice' if chosen and chosen.info['requested']['kind'] in ('EndManaWindow','BeginOrderedCosts')
                       else 'failed_branch_choice')
        kind = 'attempt_failed'
        witness = {}
        cause = (receipt or {}).get('reason')
        if branch.abort:
            kind = 'combat_payment_rollback' if branch.family in ('attack','block') else 'special_cancel'
            cause = cause or branch.abort.info['action']['kind']
            witness['native_reset'] = dict(self._restore_witness(before, after),
                abort_action=branch.abort.info['action'], abort_revision=branch.abort.rev,
                opened_attempt_id=branch.id, restored_attempt_id=(after.get('attempt') or {}).get('attempt_id'))
            witness['abort_revision'] = branch.abort.rev
            if branch.family in ('attack','block'):
                witness['combat_payment_witness'] = dict(abort=branch.abort.info['action'],
                    restored=after['decision'], revision=after['revision'])
                self.cleanup = (after['turn'], after['step'], branch.family)
        self._emit(events,kind,cause or 'failed_without_native_reason',branch,branch.steps,before,action,after,forced,
                   selected=chosen,attribution=attribution,receipt=receipt,witness=witness,
                   retained=retained,uncertain=uncertain,abandoned=branch.revisions())

    def _partial(self, events, branch, step, before, after, forced):
        action=step.info['action']
        group = next((g for g, actions in PAYMENT_GROUPS.items() if action['kind'] in actions),None)
        pre=before.get('attempt') or {}
        post=after.get('attempt') or {}
        if action['kind']=='SubmitAttempt' and not pre.get('contributions_sealed') and post.get('contributions_sealed'):
            group='mana'
        if group:
            branch.resets.setdefault(group,[]).append(step)
        if action['kind']=='ResetCostSelection':
            group=after['decision']
            if group in MANA_DECISIONS:
                group='mana'
            edits=branch.resets.pop(group,[])+[step]
            chosen=self._choice(edits)
            self._emit(events,'selection_reset','ResetCostSelection',branch,edits,before,action,after,forced,
                       selected=chosen,attribution='failed_branch_choice',
                       witness={'native_reset':self._restore_witness(before,after)})
            dropped={s.rev for s in edits}
            branch.steps[:]=[s for s in branch.steps if s.rev not in dropped]
        # A committed payment or returning to an uneditable boundary closes the previous edit.
        before_cost = before.get('cast_costs') or {}
        after_cost = after.get('cast_costs') or {}
        for prev, curr in zip(before_cost.get('clauses', ()), after_cost.get('clauses', ())):
            if curr['paid'] and not prev['paid']:
                clause = curr['clause']
                name = next(iter(clause)) if isinstance(clause, dict) else clause
                paid_group = {'Mana': 'mana', 'Teamwork': 'teamwork_payment', 'Conspire': 'conspire_payment',
                              'OriginEvidence': 'evidence', 'OriginForage': 'forage',
                              'Additional': 'additional_cost', 'OriginCounters': 'additional_cost'}.get(name)
                branch.resets.pop(paid_group, None)
        if not post.get('can_reset_selection'):
            branch.resets.clear()

    def applied(self,before,action,after,*,forced=False,requested=None):
        """Every accepted action, using this learner's private view on *both* sides."""
        if before['schema']!=RUNTIME_SCHEMA or before['viewer']!=self.player or after['viewer']!=self.player:
            raise ValueError('Backup tracking needs the owning schema-227 view')
        if after['revision']<=before['revision']:
            raise ValueError('Uncommitted native action')
        requested=_plain(requested if requested is not None else action)
        action=_plain(action)
        step=self._decision(before,action,requested,forced)
        forced = step.info['forced']
        events=[]
        old,new=before.get('attempt') or {},after.get('attempt') or {}
        last=after.get('last_attempt_outcome') or {}
        own=last.get('player')==self.player
        first=before['revision']+1
        origin=next((r for r in (new,last) if r.get('attempt_id')==first and r.get('player')==self.player),None)
        if old.get('player') != self.player:
            old = {}
        if new.get('player') != self.player:
            new = {}
        if old and old['attempt_id'] not in self.frames:
            self.frames[old['attempt_id']]=Branch(old['attempt_id'],old.get('parent_attempt_id'),'unknown')
        if origin:
            parent=origin.get('parent_attempt_id',old.get('attempt_id'))
            frame=Branch(first,parent,family(action,origin))
            self.frames[first]=frame
        else:
            frame=self.frames.get(old.get('attempt_id'))
        if frame:
            frame.steps.append(step)
            step.effect=_library_changed(before,after) and action['kind']!='ChooseManaRollback'
            if action['kind']=='ChooseManaRollback' and before.get('mana_rollback'):
                frame.recovery.append((step.rev,dict(before['mana_rollback'],keep=action['keep'])))
            if action['kind'] in ABORTS:
                frame.abort=step
            self._partial(events,frame,step,before,after,forced)

        if (own and last['outcome'] in ('failed','completed') and last['attempt_id'] not in self.finished
                and last != before.get('last_attempt_outcome')):
            identity=last['attempt_id']
            branch=self.frames.pop(identity,Branch(identity,None,'unknown'))
            self.finished.add(identity)
            if last['outcome']=='failed':
                self._attempt_event(events,branch,before,action,after,forced,last)
                if branch.parent in self.frames:
                    self.frames[branch.parent].children.extend(branch.kept_events)
            elif branch.parent in self.frames and branch.steps:
                self.frames[branch.parent].children.append((card(branch.steps[0].info['action']),branch.revisions()))
        # Explicit legacy aborts may restore with no failed-attempt receipt. A
        # sequence of ChooseManaRollback decisions still belongs to just one abort.
        if frame and frame.id in self.frames and new.get('attempt_id')!=frame.id and not origin:
            if frame.abort:
                self._attempt_event(events,frame,before,action,after,forced,None)
                if frame.parent in self.frames:
                    self.frames[frame.parent].children.extend(frame.kept_events)
            self.frames.pop(frame.id,None)
        if before['actor']==self.player:
            self._declarations(events,step,before,after,forced)
            self._outside(events,step,before,after,forced)
        return events

    def _declarations(self,events,step,before,after,forced):
        phase=before['decision']
        if phase not in DECLARATIONS:
            return
        fam='block' if phase=='blockers' else 'attack'
        key=(before['turn'],before['step'],fam)
        draft=self.drafts.setdefault(key,Branch(None,None,fam))
        action=step.info['action']
        if action['kind'] in PICKS:
            draft.steps.append(step)
            self.cleanup=None
        finish,cancel,payment=DECLARATIONS[phase]
        if action['kind']==cancel:
            field='blocks' if fam=='block' else 'attack_declarations'
            if after['decision']!=phase or after['actor']!=self.player or after[field]:
                raise ValueError('Combat cancel failed to restore empty native draft')
            draft.steps.append(step)
            chosen=None if self.cleanup==key else self._choice(draft.steps)
            cause=('payment_cleanup' if self.cleanup==key else 'rejected_finish' if step.info['requested']['kind']==finish
                   else 'forced_dead_end' if forced else 'voluntary_cancel')
            witness=dict(restored_declaration=after[field],prior_declaration=before[field],
                         native_reset=self._restore_witness(before,after))
            self._emit(events,'combat_cancel',cause,draft,draft.steps,before,action,after,forced,
                       selected=chosen,attribution='declaration_choice',witness=witness)
            self.drafts.pop(key)
            self.cleanup=None
        elif action['kind']==finish and not after.get(payment):
            self.drafts.pop(key,None)
        self.drafts={k:v for k,v in self.drafts.items() if k[:2]==(after['turn'],after['step'])}

    def _outside(self,events,step,before,after,forced):
        action=step.info['action']
        for cancel,phase in OUTSIDE.items():
            if before['decision']!=phase and after['decision']!=phase:
                continue
            branch=self.outside.get(cancel)
            if action['kind']==cancel:
                branch=branch or Branch(None,None,'special_action')
                branch.steps.append(step)
                chosen=self._choice(branch.steps)
                self._emit(events,'special_cancel',cancel,branch,branch.steps,before,action,after,forced,
                           selected=chosen,attribution='failed_branch_choice',
                           witness={'native_reset':self._restore_witness(before,after)})
                self.outside.pop(cancel,None)
            elif after['decision']==phase and any(a['kind']==cancel for a in after['actions']):
                if not branch:
                    branch=self.outside[cancel]=Branch(None,None,'special_action')
                branch.steps.append(step)
            else:
                self.outside.pop(cancel,None)
