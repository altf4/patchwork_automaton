"""Pinned staged-attempt API and explicit inputs for fresh imitation learning."""
from collections.abc import Mapping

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


_SOURCE_PLAY_KINDS = ('GraveyardArtifactCreatureFinality', 'GraveyardOrOutsidePermanent')


def _source_ref(ref):
    return (isinstance(ref, Mapping) and set(ref) == {'card', 'generation'}
            and all(type(i) is int and i >= 0 for i in ref.values()))


def validate(raw):
    if (raw.get('schema'), raw.get('catalogue'), raw.get('action_contract')) != (
            RUNTIME_SCHEMA, CATALOGUE, ACTION_CONTRACT):
        raise UnsupportedInteraction('Unvalidated PR 687 observation')
    if raw.get('exiled_copy_grants') != []:
        raise UnsupportedInteraction('Current staged Hartford features do not support exiled_copy_grants')
    # RustMage spends this once-per-turn permission and removes its legal options.
    # The frozen actor sees availability through the exact menu on every decision.
    uses = raw.get('source_play_uses')
    if not isinstance(uses, (list, tuple)) or any(
            not isinstance(row, Mapping) or set(row) != {'source', 'kind', 'turn'}
            or not _source_ref(row['source']) or row['kind'] not in _SOURCE_PLAY_KINDS
            or type(row['turn']) is not int or row['turn'] != raw.get('turn') for row in uses):
        raise UnsupportedInteraction('Invalid schema-227 source_play_uses')


def _source_graveyard(action):
    land = action['kind'] == 'PlaySourceGraveyardLand'
    fields = {'kind', 'card', 'source', 'play_kind'}
    if not land:
        fields.update(('face', 'flash_surcharge'))
    if (set(action) != fields or type(action['card']) is not int or action['card'] < 0
            or not _source_ref(action['source']) or action['play_kind'] not in _SOURCE_PLAY_KINDS):
        raise UnsupportedInteraction('Invalid schema-227 source graveyard play')
    finality = action['play_kind'] == 'GraveyardArtifactCreatureFinality'
    # The existing graveyard-permanent row already has both needed object roles.
    # "card" is the spell/land being played; "permission" is the granting object.
    permanent_type = 'Land' if land else 'Creature' if finality else None
    projected = dict(kind='PlayGraveyardPermanent', card=action['card'],
                     permission=action['source'], permanent_type=permanent_type)
    if land:
        if finality:
            raise UnsupportedInteraction('Finality permission cannot play a land')
        return projected, {}
    flags = {'runtime.AnnounceGraveyardPaid': True}
    if finality:
        flags['runtime.AnnounceGraveyardFinality'] = True
    if type(action['flash_surcharge']) is not bool:
        raise UnsupportedInteraction('Invalid source-play flash surcharge')
    if action['flash_surcharge']:
        flags['runtime.AnnounceGraveyardFlashSurcharge'] = True
    face = action['face']
    if face == 'Back':
        flags['runtime.AnnounceGraveyardBack'] = True
    elif face in ('RoomLeft', 'RoomRight'):
        flags['runtime.AnnounceGraveyardRoom'] = True
        flags['ordinal'] = int(face == 'RoomRight')
    elif face != 'Normal':
        # The pinned engine tests the chosen face itself for a permanent type.
        raise UnsupportedInteraction(f'Unsupported source-play permanent face: {face!r}')
    return projected, flags


def project_action(action):
    from .runtime_213 import project_action as legacy
    kind = action['kind']
    if kind in ('AnnounceSourceGraveyard', 'PlaySourceGraveyardLand'):
        return _source_graveyard(action)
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
