"""Observe removal actually beating protection, and evasion applied after a block."""
from functools import lru_cache
import re

from .blunder_rules import CREATURE, _catalogue, _field_payoff, _ordinary, _source_rule, _text


BITS = {'flying': 1, 'hexproof': 4096, "can't be blocked": 16384, 'indestructible': 8192, 'menace': 32768}
_RECIPIENT = r'(?:another |this |target |another target )?(?:creature|permanent)(?: you control)?'
_EVASION = re.compile(rf"{_RECIPIENT}(?: with power [0-9]+ or less)? (?:gains (flying|menace) until end of turn|"
                      r"(can't be blocked) this turn)\.")
_PROTECT = re.compile(r'target (?:permanent|creature)(?: you control)? (?:gets \+[0-9]+/\+[0-9]+ and )?gains '
                      r'(?:(?:deathtouch|trample) and )?(indestructible|hexproof) until end of turn\.')
_COST = re.compile(r'(?:\{[0-9wubrg/t]+\}(?:, )?)+')
_WINDOW = ('Blockers', 'FirstStrikeDamage', 'CombatDamage')


@lru_cache(maxsize=None)
def _spell_form(name):
    card = _catalogue().get(name)
    text = _text(name) or ''
    if card is None or not {'Instant', 'Sorcery'}.intersection(card.type_line.split(' — ')[0].split()):
        return None
    match = _PROTECT.fullmatch(text)
    if match:
        return 'protection', match[1]
    match = _EVASION.fullmatch(text)
    if match:
        return 'evasion', match[1] or match[2]
    return None


@lru_cache(maxsize=None)
def _ability_form(name):
    """Only whole evasion abilities paid with mana/tapping, identified again at resolution."""
    forms = []
    for line in (_text(name) or '').splitlines():
        cost, _, effect = line.partition(': ')
        match = _EVASION.fullmatch(effect)
        if match and _COST.fullmatch(cost):
            forms.append((match[1] or match[2], effect.startswith('this creature')))
        elif 'gains flying' in effect or 'gains menace' in effect or "can't be blocked" in effect:
            # Multiple ways to grant evasion on the same printed source are ambiguous.
            return None
    return forms[0] if len(forms) == 1 else None


def supported_window_cast(item):
    return _ordinary(item, item.get('controller')) and _spell_form((item.get('source') or {}).get('card')) is not None


def _recipient(raw, item, self_only=False):
    targets = item.get('targets', ())
    src = item['source']
    if self_only and not targets:
        ref = src.get('object')
    elif len(targets) == 1:
        target = targets[0]
        ref = target.get('object')
        if not ref or target.get('target') != {'Card': ref['card']}:
            return None
    else:
        return None
    return next((o for o in raw['objects'] if o.get('zone') == 'Battlefield' and o.get('reference') == ref
                 and o.get('controller') == item['controller'] and o['kinds'] & CREATURE), None)


def _blocked(raw, card):
    return (raw['step'] in _WINDOW and raw.get('decision') == 'priority' and raw.get('active') == card['controller']
            and any(d['card'] == card['id'] and d.get('blocked') is True for d in raw.get('attack_declarations', ()))
            and any(pair[1] == card['id'] for pair in raw.get('blocks', ())))


def _safe_field(raw, seat, evasion):
    for obj in raw['objects']:
        if obj.get('zone') != 'Battlefield':
            continue
        if _field_payoff(obj, {'cast', 'target', 'damage', 'death'}, seat):
            return False
        text = _text(obj.get('name')) or ''
        if evasion and re.search(r'(?:with|has|lose|lost|gains?) (?:flying|menace)|another combat|additional combat', text):
            # The pure granting ability itself is expected. Other static/triggered rewards abstain.
            if not _ability_form(obj.get('name')) or any(
                re.search(r'with (?:flying|menace)|has (?:flying|menace)|additional combat|another combat', l)
                for l in text.splitlines()
            ):
                return False
    return not any(raw.get(k) for k in ('additional_combats', 'temporary_controls', 'retarget', 'delayed_returns',
                                        'delayed_sacrifices', 'death_exile_replacements', 'replacement_choice'))


def _removal_zone(threat, keyword, recipient):
    seat = threat.get('controller')
    if seat == recipient['controller'] or not _ordinary(threat, seat):
        return None
    name = (threat.get('source') or {}).get('card')
    rule = _source_rule(name)
    text = _text(name) or ''
    if not rule:
        return None
    if rule[0] == 'sweep' and not threat.get('targets'):
        if 'exile all creatures' in text:
            return 'Exile'
        if keyword == 'hexproof' and 'destroy all creatures' in text:
            return 'Graveyard'
    if keyword == 'indestructible' and rule[0] == 'remove' and text.startswith('exile target'):
        targets = threat.get('targets', ())
        if (len(targets) == 1 and targets[0].get('object') == recipient['reference']
                and targets[0].get('target') == {'Card': recipient['id']}):
            return 'Exile'
    return None


def _grant(raw, watch):
    return any(row.get('recipient') == watch['recipient']
               and (row.get('origin') or {}).get('Resolution', {}).get('source') == watch['source']
               and ((row.get('keywords', 0) | row.get('rules', 0)) & watch['bit'])
               for row in raw.get('keyword_effects', ()))


class WindowBlunders:
    def __init__(self):
        self.activation = None
        self.watch = None
        self.late = []
        self.last_pass = False

    def _start(self, raw, item, origin, seq, form, self_only=False):
        kind, keyword = form
        seat = item['controller']
        stack = raw['stack']
        if stack[-1]['id'] != item['id'] or len(stack) != (2 if kind == 'protection' else 1):
            return
        obj = _recipient(raw, item, self_only)
        if not obj or not _safe_field(raw, seat, kind == 'evasion'):
            return
        src = item['source'].get('object')
        bit = BITS[keyword]
        if not src or not obj.get('reference') or obj.get('keywords', 0) & bit:
            return
        if any(row.get('recipient') == obj['reference'] and ((row.get('keywords', 0) | row.get('rules', 0)) & bit)
               for row in raw.get('keyword_effects', ())):
            return
        event = dict(seat=seat, card=origin['card'], turn=origin['turn'], step=origin['step'], seq=origin['seq'],
                     commit_seq=seq, stack_id=item['id'], target={'Card': obj['id']})
        zone = None
        if kind == 'protection':
            zone = _removal_zone(stack[0], keyword, obj)
            if not zone:
                return
            name = stack[0]['source']['card']
            event.update(kind='wrong_protection', threat=name,
                         reason=f'{keyword.capitalize()} resolved, then {name} removed the same creature.')
        else:
            if not _blocked(raw, obj):
                return
            event.update(kind='late_evasion', reason='Evasion resolved after blockers. The attacker stayed blocked.')
        self.watch = dict(event=event, source=src, recipient=obj['reference'], bit=BITS[keyword], zone=zone,
                          ids=[s['id'] for s in stack], granted=False)

    def commit(self, raw, item, cast, seq):
        if not supported_window_cast(item):
            return
        self._start(raw, item, cast, seq, _spell_form(cast['card']))

    def _follow(self, raw, seq):
        w = self.watch
        if w is None:
            return []
        ids = [s['id'] for s in raw['stack']]
        if ids == w['ids'] and raw['turn'] == w['event']['turn']:
            return []
        self.watch = None
        # An intervening response, a retarget, a counter, or a zone change by a cost
        # cannot serve as evidence that the two original spells caused this result.
        if ids != w['ids'][:-1] or not self.last_pass or raw['turn'] != w['event']['turn']:
            return []
        obj = next((o for o in raw['objects'] if o['id'] == w['recipient']['card']), None)
        if obj is None:
            return []
        if not w['granted']:
            if obj.get('reference') != w['recipient'] or obj.get('zone') != 'Battlefield' or not _grant(raw, w):
                return []
            if not w['zone']:
                if _blocked(raw, obj):
                    self.late.append(dict(event=w['event'], evidence_seq=seq))
                return []
            w.update(ids=ids, granted=True)
            self.watch = w
            return []
        ref = obj.get('reference') or {}
        if (obj.get('zone') == w['zone'] and ref.get('generation') == w['recipient']['generation'] + 1
                and ref.get('card') == w['recipient']['card']):
            return [dict(w['event'], evidence_seq=seq)]
        return []

    def advance(self, raw, seq, source, actions):
        events = []
        if self.late:
            for candidate in self.late:
                if raw['turn'] != candidate['event']['turn'] or raw.get('outcome'):
                    events.append(dict(candidate['event'], evidence_seq=candidate['evidence_seq']))
            if (events or raw['step'] in ('BeginCombat', 'Attackers') or raw.get('additional_combats')):
                self.late.clear()
        events.extend(self._follow(raw, seq))
        if self.activation:
            origin, form, slot, ref = self.activation
            stack = raw['stack']
            item = stack[-1] if stack else {}
            if (item.get('kind') == {'ActivatedAbility': {'ability': slot}} and item.get('controller') == origin['seat']
                    and (item.get('source') or {}).get('object') == ref and not item.get('is_copy')
                    and not item.get('borrowed_slot') and origin['turn'] == raw['turn']):
                keyword, self_only = form
                self._start(raw, item, origin, seq, ('evasion', keyword), self_only)
                self.activation = None
            elif ((raw.get('announcing') or {}).get('source') or {}).get('object') != ref:
                self.activation = None
        if (source == 'policy' and raw.get('step') in _WINDOW and raw.get('decision') == 'priority'
                and not raw['stack'] and raw.get('blocks') and raw.get('active') == raw.get('actor')):
            for act in actions:
                if act.get('kind') in ('Activate', 'AnnounceActivate'):
                    obj = next((o for o in raw['objects'] if o['id'] == act['card'] and o['zone'] == 'Battlefield'), None)
                    form = _ability_form(obj['name']) if obj else None
                    if form and obj.get('controller') == raw['actor'] and obj.get('reference') is not None:
                        origin = dict(seat=raw['actor'], card=obj['name'], turn=raw['turn'], step=raw['step'], seq=seq)
                        self.activation = origin, form, act['ability'], obj['reference']
        self.last_pass = bool(actions) and all(a.get('kind') == 'Pass' for a in actions)
        return events
