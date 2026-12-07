"""Witness a pure damage spell wasted on a creature at the end of the turn."""

from functools import lru_cache
import re

from .blunder_answers import INDESTRUCTIBLE
from .blunder_rules import CREATURE, _catalogue, _field_payoff, _ordinary, _source_rule, _text


@lru_cache(maxsize=None)
def _burn_amount(name):
    rule = _source_rule(name)
    if rule and rule[0] == 'burn':
        return rule[1][0]
    card = _catalogue().get(name)
    if card and {'Instant', 'Sorcery'}.intersection(card.type_line.split(' — ')[0].split()):
        match = re.fullmatch(r'~ deals ([1-9]\d*) damage to target creature\.', _text(name) or '')
        if match:
            return int(match[1])
    return None


def supported_damage_cast(item):
    return (_ordinary(item, item.get('controller')) and
            _burn_amount((item.get('source') or {}).get('card')) is not None)


def _binding(ref):
    return (ref['card'], ref['generation']) if ref else None


class WastedDamage:
    def __init__(self):
        self._watch = None

    def target_menu(self, raw, actions, cast, *, announcing):
        """Keep bindings for creatures the native action menu offered."""
        if not _burn_amount(cast['card']) or cast['step'] != 'End':
            return
        if announcing:
            if raw.get('decision') != 'targets' or not any(a.get('kind') == 'ChooseTarget' for a in actions):
                return
            offered = [a['target'] for a in raw['actions'] if a.get('kind') == 'ChooseTarget']
        else:
            if not any(a.get('kind') == 'Cast' for a in actions):
                return
            offered = [a.get('target') for a in raw['actions']
                       if a.get('kind') == 'Cast' and a.get('card') == cast['card_id']]
        blocked = {target['Card'] for target in offered if target and 'Card' in target}
        cast['damage_candidates'] = {_binding(obj.get('reference')) for obj in raw['objects']
                                     if obj['id'] in blocked and obj['zone'] == 'Battlefield'}

    def commit(self, raw, item, cast, seq):
        candidates = cast.get('damage_candidates')
        seat = item['controller']
        if (not candidates or raw['step'] != 'End' or raw.get('active') == seat or len(raw['stack']) != 1
                or not cast['clear_stack'] or not supported_damage_cast(item) or item.get('source_keywords')
                or any(raw.get(k) for k in ('retarget', 'temporary_controls', 'delayed_returns', 'delayed_sacrifices',
                                            'death_exile_replacements', 'replacement_choice', 'additional_combats'))):
            return
        field = [obj for obj in raw['objects'] if obj['zone'] == 'Battlefield']
        if any(_field_payoff(obj, {'cast', 'target', 'damage', 'death'}, seat) for obj in field):
            return
        if any(re.search(r'damage[^.]*(?:instead|prevent)|protection from', _text(obj.get('name')) or '') for obj in field):
            return
        targets = item.get('targets', ())
        if len(targets) != 1 or not targets[0].get('object'):
            return
        target = _binding(targets[0]['object'])
        enemies = {_binding(obj.get('reference')): obj for obj in field
                   if obj['controller'] != seat and obj['kinds'] & CREATURE}
        chosen = enemies.get(target)
        if not chosen or chosen.get('attached_to') or chosen.get('keywords', 0) & INDESTRUCTIBLE:
            return
        amount = _burn_amount(cast['card'])
        if chosen['toughness'] <= chosen['damage'] + amount:
            return
        attached = {obj.get('attached_to') for obj in field}
        alternative = next((obj for ref, obj in enemies.items() if ref in candidates and ref != target
                            and obj['power'] >= max(1, chosen['power'])
                            and obj.get('owner') == obj['controller'] and chosen.get('owner') == chosen['controller']
                            and obj['id'] not in attached and chosen['id'] not in attached
                            and not obj.get('keywords', 0) & INDESTRUCTIBLE
                            and obj['toughness'] <= obj['damage'] + amount), None)
        if alternative is None:
            return
        event = dict(kind='waste_nonlethal_damage', seat=seat, card=cast['card'], seq=cast['seq'], commit_seq=seq,
                     turn=cast['turn'], step=cast['step'], stack_id=item['id'],
                     target={'Card': chosen['id']}, alternative={'Card': alternative['id']},
                     damage=amount, reason='Damage wore off on the chosen creature. A legal opposing target of equal or greater power would have died.')
        self._watch = dict(event=event, target=target, amount=amount, marked=chosen['damage'], resolved=False)

    def advance(self, raw, seq, actions):
        watch = self._watch
        if watch is None:
            return None
        event = watch['event']
        chosen = next((obj for obj in raw['objects'] if _binding(obj.get('reference')) == watch['target']
                       and obj['zone'] == 'Battlefield'), None)
        if (chosen is None or raw.get('outcome') or
                any(a.get('kind') not in ('Pass', 'Discard') for a in actions)):
            self._watch = None
            return None
        stack = raw['stack']
        if stack and [item['id'] for item in stack] != [event['stack_id']]:
            self._watch = None
        elif not stack and chosen['damage'] == watch['marked'] + watch['amount']:
            watch['resolved'] = True
        elif not stack and watch['resolved'] and chosen['damage'] == 0:
            self._watch = None
            if raw['turn'] != event['turn'] or raw['step'] == 'Cleanup':
                return dict(event, evidence_seq=seq)
        elif not stack:
            self._watch = None
        return None
