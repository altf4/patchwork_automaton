"""Pinned staged-attempt API and explicit inputs for fresh imitation learning."""
from .runtime_225 import CATALOGUE, project_categories
from ..errors import UnsupportedInteraction

# Live engine artifact admission is distinct from the feature contract's origin.
# This evaluation admits the exact proposal-filter build on the frozen feature schema.
FEATURE_RUNTIME_REVISION = 'd1fbfb365dd039b2bd9d3bd6bc8000002729871e'
RUNTIME_REVISION = '91a7111f4d2557fb9a7f92c8d194b979c158ba67'
RUNTIME_SCHEMA = 227
ACTION_CONTRACT = 'staged_attempts_v1'
STAGES = ('declare', 'generate_mana', 'pay_costs', 'recover')
OUTCOMES = ('completed', 'incomplete', 'recovering', 'failed')
FAILURES = ('unsatisfied_mana', 'unsatisfied_material', 'unsatisfied_declaration', 'incomplete_payment')
CONTROLS = ('EndManaWindow', 'SubmitAttempt', 'ResetCostSelection', 'ChooseConspireObject', 'DeclareBargain')
CONTEXT_FLAGS = ('staged.known', 'staged.present', 'staged.own', 'staged.nested',
    'staged.mana_window_closed', 'staged.contributions_sealed', 'staged.can_end_mana_window',
    'staged.can_submit', 'staged.can_reset_selection', 'staged.last_present',
    'staged.last_own', 'staged.last_same_turn')
CONTEXT_FLAGS += tuple('staged.stage.'+s for s in STAGES)
CONTEXT_FLAGS += tuple('staged.last.'+s for s in OUTCOMES)
CONTEXT_FLAGS += tuple('staged.failure.'+s for s in FAILURES)
CONTEXT_NUMBERS = tuple('staged.cost.'+c for c in ('white','blue','black','red','green','colorless','generic'))
LOCAL_FLAGS = tuple('staged.action.'+s for s in CONTROLS) + ('staged.failed_source_retry',)


def context(raw):
    # Converter-produced contexts must be causal, independently audited inputs.
    # Provenance and source labels are intentionally not accepted here.
    if raw.get('schema') != RUNTIME_SCHEMA:
        supplied=dict(raw.get('_staged_context') or {})
        if set(supplied)-set(CONTEXT_FLAGS)-set(CONTEXT_NUMBERS):
            raise UnsupportedInteraction('Unknown reconstructed staged input')
        return supplied
    validate(raw)
    result={'staged.known':True}
    attempt=raw.get('attempt')
    if attempt:
        if attempt['stage'] not in STAGES:raise UnsupportedInteraction('Unknown attempt stage')
        result.update({'staged.present':True, 'staged.own':attempt['player']==raw['actor'],
                       'staged.nested':attempt.get('parent_attempt_id') is not None,
                       'staged.stage.'+attempt['stage']:True})
        for field in ('mana_window_closed','contributions_sealed','can_end_mana_window','can_submit','can_reset_selection'):
            result['staged.'+field]=attempt[field]
        cost=attempt.get('locked_cost')
        if cost is not None:
            values=list(cost['colored'])+[cost['generic']]
            if len(values)!=7 or any(type(v) is not int or v<0 for v in values):
                raise UnsupportedInteraction('Invalid locked cost')
            result.update(zip(CONTEXT_NUMBERS,values,strict=True))
        reason=attempt.get('failure')
        if reason is not None:
            if reason not in FAILURES:raise UnsupportedInteraction('Unknown attempt failure')
            result['staged.failure.'+reason]=True
    last=raw.get('last_attempt_outcome')
    if last:
        if last['outcome'] not in OUTCOMES:raise UnsupportedInteraction('Unknown attempt outcome')
        result.update({'staged.last_present':True,'staged.last_own':last['player']==raw['actor'],
                       'staged.last_same_turn':last['turn']==raw['turn'],
                       'staged.last.'+last['outcome']:True})
    return result


def action_context(raw,action):
    last=raw.get('last_attempt_outcome') or {}
    source=action.get('card',action.get('source',action.get('object')))
    if hasattr(source,'get'):source=source.get('card')
    previous=last.get('source') or {}
    retry=(last.get('outcome')=='failed' and last.get('player')==raw['actor']
           and last.get('turn')==raw['turn'] and source is not None
           and source==previous.get('card') and action.get('ability')==last.get('ability'))
    return {'staged.failed_source_retry':retry}


def validate(raw):
    if (raw.get('schema'), raw.get('catalogue'), raw.get('action_contract')) != (
            RUNTIME_SCHEMA, CATALOGUE, ACTION_CONTRACT):
        raise UnsupportedInteraction('Unvalidated PR 687 observation')
    for field in ('exiled_copy_grants', 'source_play_uses'):
        if raw.get(field) != []:
            raise UnsupportedInteraction('Current staged Hartford features do not support ' + field)


def project_action(action):
    from .runtime_213 import project_action as legacy
    kind = action['kind']
    if kind == 'ChooseConspireObject' and set(action) == {'kind', 'object'}:
        return dict(kind='ChooseHandCard', object=action['object']), {'staged.action.'+kind:True}
    if kind == 'DeclareBargain' and set(action) == {'kind', 'pay'}:
        return dict(kind='ChooseOptional', accept=action['pay']), {'staged.action.'+kind:True}
    if kind in ('EndManaWindow', 'SubmitAttempt', 'ResetCostSelection'):
        if set(action)!={'kind'}:raise UnsupportedInteraction('Unexpected attempt-control payload')
        # A shared parameterless base row plus a distinct learned categorical
        # column. The exact original action/Response remains the execution label.
        return dict(kind='FinishLibrarySelection'), {'staged.action.'+kind:True}
    projected, extra = legacy(action)
    return project_categories(projected), extra
