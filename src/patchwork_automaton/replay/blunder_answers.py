"""Public evidence that a pure destroy or counter spell cannot help at commitment."""
from collections.abc import Mapping

from .blunder_catalogue import object_definition, spell_definition
from .blunder_effects import _selected
from .blunder_rules import _field_payoff, _ordinary, pure_effect, source_definition


# RustMage observation schema 227, Keywords in crates/engine/src/cards.rs.
HEXPROOF = 4096
INDESTRUCTIBLE = 8192


def _ref(ref):
    if isinstance(ref, Mapping) and isinstance(ref.get('card'), int) and isinstance(ref.get('generation'), int):
        return ref['card'], ref['generation']
    return None


def _answer_kind(name):
    # Payments which change public objects can provide their own payoff even
    # when the resolution itself is ineffective.
    if (spell_definition(name) or {}).get('payment_side_effects'):
        return None
    effect = pure_effect(name) or {}
    return {'Counter': 'counter', 'Destroy': 'destroy'}.get(effect.get('op'))


def _field(raw):
    return [obj for obj in raw['objects'] if obj.get('zone') == 'Battlefield' and not obj.get('phased_out')]


def _no_payoff(raw, field, seat):
    if raw.get('retarget') or raw.get('replacement_choice') or raw.get('temporary_controls'):
        return False
    return all(not _field_payoff(obj, {'cast', 'target'}, seat) for obj in field)


def _uncounterable(raw, spell, field):
    if spell['id'] in (raw.get('uncounterable_spell_ids') or ()):
        return True  # For example, Cavern of Souls actually paid for this spell.
    if spell.get('is_copy') or (spell.get('cast') or {}).get('face', 'Normal') != 'Normal':
        return False
    spell_rules = source_definition(spell) or {}
    if spell_rules.get('cannot_be_countered'):
        return True
    for obj in field:
        if (obj.get('abilities') is not None or obj.get('copy_recipe') or obj.get('temporary_copy')
                or obj.get('face')):
            continue
        rules = object_definition(obj) or {}
        if 'StackItemsCannotBeCountered' in rules.get('statics', ()):
            return True
        if (obj.get('controller') == spell['controller']
                and rules.get('uncounterable_kinds', 0) & spell_rules.get('kinds', 0)):
            return True
    return False


def _dead_target(raw, spell, bound, by_id):
    target = bound.get('target')
    if not isinstance(target, Mapping):
        return False
    if 'Stack' in target:
        return all(other['id'] != target['Stack'] for other in raw['stack'])
    ref = _ref(bound.get('object'))
    if ref is None:
        return False
    if target == {'Spell': ref[0]}:
        return not any(other['kind'] == 'Spell' and _ref((other.get('source') or {}).get('object')) == ref
                       for other in raw['stack'])
    if target != {'Card': ref[0]}:
        return False
    obj = by_id.get(ref[0])
    if obj is not None and _ref(obj.get('reference')) is not None and _ref(obj['reference']) != ref:
        return True  # Same physical card, different object after a zone change.
    # A hidden card proves target loss only when the original compiled target
    # group could bind it exclusively as a battlefield permanent.
    _, branch = _selected(spell)
    groups = (branch or {}).get('target_groups', ())
    group = bound.get('group', 0)
    zones = set(groups[group]['zones']) if type(group) is int and 0 <= group < len(groups) else set()
    battlefield_target = bool(zones) and zones <= {'battlefield', 'any'}
    if obj is None or obj.get('zone') != 'Battlefield':
        return battlefield_target
    if _ref(obj.get('reference')) == ref:
        if obj.get('phased_out'):
            return True
        return bool(battlefield_target and obj.get('controller') != spell['controller']
                    and obj.get('keywords', 0) & HEXPROOF)
    return False


def _counter_failure(raw, spell, field):
    if _uncounterable(raw, spell, field):
        return 'counter_uncounterable'
    targets = spell.get('targets', ())
    if targets:
        by_id = {obj['id']: obj for obj in raw['objects']}
        if all(_dead_target(raw, spell, bound, by_id) for bound in targets):
            return 'counter_fizzling_spell'
    return None


def answer_context(raw, card_name):
    """Record only targets known to be ineffective before the policy chose to cast."""
    kind = _answer_kind(card_name)
    if kind is None:
        return None
    seat, stack = raw['actor'], raw['stack']
    field = _field(raw)
    if kind == 'counter' and stack:
        failures = {}
        for spell in stack:
            if spell['kind'] != 'Spell' or spell.get('controller') == seat:
                continue
            failure = _counter_failure(raw, spell, field)
            # A higher stack item can itself change the lower spell's targets.
            if failure == 'counter_uncounterable' or (failure and spell['id'] == stack[-1]['id']):
                failures[spell['id']] = failure
        if failures and _no_payoff(raw, field, seat):
            return dict(kind='counter', failures=failures)
    if kind == 'destroy' and not stack:
        refs = {_ref(obj.get('reference')) for obj in field if obj.get('keywords', 0) & INDESTRUCTIBLE}
        refs.discard(None)
        if refs and _no_payoff(raw, field, seat):
            return dict(kind='destroy_indestructible', refs=refs)
    return None


def classify_answer(raw, item, cast):
    """Require the same wasted answer before announcement and after commitment."""
    before = cast.get('answer_context')
    if not before or not _ordinary(item, item['controller']) or len(item.get('targets', ())) != 1:
        return None
    expected = 'destroy' if before['kind'] == 'destroy_indestructible' else 'counter'
    if _answer_kind((item.get('source') or {}).get('card')) != expected:
        return None
    field = _field(raw)
    if not _no_payoff(raw, field, item['controller']):
        return None
    stack, bound = raw['stack'], item['targets'][0]
    if not stack or stack[-1]['id'] != item['id']:
        return None
    target = bound.get('target')
    if before['kind'] == 'destroy_indestructible':
        ref = _ref(bound.get('object'))
        if ref in before['refs'] and target == {'Card': ref[0]} and any(
                _ref(obj.get('reference')) == ref and obj.get('keywords', 0) & INDESTRUCTIBLE for obj in field):
            return dict(kind=before['kind'], target=dict(target),
                        reason='The target already had indestructible when the pure destroy spell was cast.')
        return None
    for victim in stack[:-1]:
        failure = before['failures'].get(victim['id'])
        if not failure or victim.get('kind') != 'Spell' or victim.get('controller') == item['controller']:
            continue
        source = victim.get('source') or {}
        if target != {'Stack': victim['id']}:
            ref = _ref(bound.get('object'))
            if target != {'Spell': source.get('id')} or ref is None or ref != _ref(source.get('object')):
                continue
        if failure == 'counter_fizzling_spell' and victim['id'] != stack[-2]['id']:
            return None
        if _counter_failure(raw, victim, field) != failure:
            return None
        reason = ('The targeted spell was publicly uncounterable.' if failure == 'counter_uncounterable'
                  else 'All targets of the opposing spell were already illegal when the counter was cast.')
        return dict(kind=failure, target=dict(target), target_spell=source.get('card'), reason=reason)
    return None
