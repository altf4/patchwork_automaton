"""Public evidence that a pure destroy or counter spell cannot help at commitment."""
from collections.abc import Mapping
from functools import lru_cache

from .blunder_rules import _catalogue, _field_payoff, _ordinary, _source_rule, _text


# RustMage observation schema 227, Keywords in crates/engine/src/cards.rs.
HEXPROOF = 4096
INDESTRUCTIBLE = 8192


def _ref(ref):
    if isinstance(ref, Mapping) and isinstance(ref.get('card'), int) and isinstance(ref.get('generation'), int):
        return ref['card'], ref['generation']
    return None


@lru_cache(maxsize=None)
def _answer_kind(name):
    rule = _source_rule(name)
    if rule and rule[0] == 'counter':
        return 'counter'
    if rule and rule[0] == 'remove' and _text(name).startswith('destroy target '):
        return 'destroy'
    return None


def _field(raw):
    return [obj for obj in raw['objects'] if obj.get('zone') == 'Battlefield' and not obj.get('phased_out')]


def _no_payoff(raw, field, seat):
    if raw.get('retarget') or raw.get('replacement_choice') or raw.get('temporary_controls'):
        return False
    return all(not _field_payoff(obj, {'cast', 'target'}, seat) for obj in field)


def _uncounterable(raw, spell, field):
    if spell['id'] in (raw.get('uncounterable_spell_ids') or ()):
        return True  # For example, Cavern of Souls actually paid for this spell.
    source = spell.get('source') or {}
    if spell.get('is_copy') or (spell.get('cast') or {}).get('face', 'Normal') != 'Normal':
        return False
    name = source.get('card')
    text = _text(name)
    if text is not None and "this spell can't be countered." in (line.strip() for line in text.splitlines()):
        return True
    card = _catalogue().get(name)
    types = set(card.type_line.split(' — ')[0].split()) if card is not None and card.layout == 'normal' else set()
    for obj in field:
        # Native abilities=None means all printed abilities available. A suppressed
        # source or a source whose rules identity differs from its name abstains.
        if ((obj.get('abilities') or {}).get('printed', True) is not True
                or obj.get('name') != obj.get('card') or obj.get('copy_recipe') or obj.get('temporary_copy')):
            continue
        lines = set((_text(obj.get('card')) or '').splitlines())
        if "spells and abilities can't be countered." in lines:
            return True
        if obj.get('controller') != spell['controller']:
            continue
        if ("spells you control can't be countered." in lines
                or ('Creature' in types and "creature spells you control can't be countered." in lines)
                or (types & {'Instant', 'Sorcery'} and "instant and sorcery spells you control can't be countered." in lines)):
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
    # If a card is now hidden, absence alone is insufficient for an unknown
    # target domain. Only the following pure spells necessarily meant a permanent.
    kind = _source_rule((spell.get('source') or {}).get('card'))
    battlefield_target = kind is not None and kind[0] in ('remove', 'pump', 'burn', 'shrink')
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
