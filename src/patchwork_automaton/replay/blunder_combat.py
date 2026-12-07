"""Witness avoidable losses and gratuitous creature deaths in native combat."""

from dataclasses import dataclass

from .blunder_catalogue import object_definition, spell_definition
from .blunder_rules import _field_payoff, _harmful_body


_PASS = {'kind': 'Pass'}
_FINISH_ATTACK = {'kind': 'FinishAttackers'}
_FINISH_BLOCK = {'kind': 'FinishBlockers'}
_END = ('Main2', 'End', 'Cleanup')
_ADMITTED = ('FinishAttackers', 'Block', 'FinishBlockers', 'AssignDamage', 'Pass')
_FIELD_RESOURCES = ('reference', 'controller', 'kinds', 'power', 'toughness', 'counters', 'keywords', 'attached_to', 'tapped')
_PLAYER_RESOURCES = ('hand_count', 'library_count', 'poison_counters', 'other_counters', 'mana',
                     'combat_red_mana', 'life_gained_this_turn', 'nonland_permanents_entered_this_turn')
_RISK = ('resolving', 'waiting_triggers', 'retarget', 'additional_combats', 'damage_doublers',
         'player_damage_shields', 'temporary_controls', 'death_exile_replacements',
         'delayed_returns', 'delayed_sacrifices', 'replacement_choice', 'zone_replacement_choice')


def _quiet(raw):
    return not raw['stack'] and not any(raw.get(key) for key in _RISK)


def _objects(raw):
    return {obj['id']: obj for obj in raw['objects'] if obj['zone'] == 'Battlefield'}


def _public(raw):
    return (
        {oid: tuple(obj.get(k) for k in _FIELD_RESOURCES) for oid, obj in _objects(raw).items()},
        {obj['id']: (obj['zone'], obj.get('reference')) for obj in raw['objects']
         if obj['zone'] in ('Graveyard', 'Exile')},
        [tuple(player.get(k) for k in _PLAYER_RESOURCES) for player in raw['players']],
        [player['life'] for player in raw['players']],
    )


def _hit(attacker):
    return max(0, attacker['power']) * (2 if attacker.get('keywords', 0) & 1024 else 1)


def _could_kill(dealer, victim):
    damage = _hit(dealer)
    return (damage > 0 and (damage + victim.get('damage', 0) >= victim['toughness']
                           or dealer.get('keywords', 0) & 128))


def _actor_view(game, raw):
    if raw.get('outcome') is None and raw['viewer'] != raw['actor']:
        return game.observe(raw['actor'])
    return raw


def _branch(game, raw, prefix):
    """Run only a short quiet combat on an independent native handle."""
    try:
        with game.clone() as probe:
            turn = raw['turn']
            view = probe.observe(raw['actor'])
            for action in prefix:
                if action not in view['actions']:
                    return None
                view = _actor_view(probe, probe.act(view, action))
            for _ in range(22):
                if view['turn'] != turn or view.get('outcome') or not _quiet(view):
                    return None
                if view['step'] in _END:
                    return _public(view)
                if view['decision'] == 'priority':
                    action = _PASS
                elif view['decision'] == 'blockers':
                    action = _FINISH_BLOCK
                elif view['decision'] == 'damage':
                    damage = view.get('damage_assignment') or {}
                    if not damage or damage['minimum'] != damage['maximum']:
                        return None
                    action = dict(kind='AssignDamage', target=damage['target'], amount=damage['minimum'])
                else:
                    return None
                if action not in view['actions']:
                    return None
                view = _actor_view(probe, probe.act(view, action))
    except (RuntimeError, ValueError):
        # Rejections on a speculative handle never affect the live game.
        return None
    return None


def _eligible_followup(raw, seat, excluded):
    index = int(seat[1])
    if raw.get('viewer') != seat and raw['players'][index]['hand_count']:
        return True
    for obj in raw['objects']:
        if obj['id'] == excluded or obj['controller'] != seat:
            continue
        if obj['zone'] not in ('Battlefield', 'Hand', 'Graveyard'):
            continue
        definition = object_definition(obj)
        if definition is None:
            return True
        if obj['zone'] == 'Graveyard' and (
            definition.get('alternate_permissions') or definition.get('activated')
            or _field_payoff(obj, {'damage', 'death'}, seat)
        ):
            return True
        if obj['zone'] == 'Hand' and (
            spell_definition(obj.get('card') or obj.get('name')) or definition.get('triggered')
            or definition.get('statics') or definition.get('has_static_modifiers')
        ):
            return True
        if obj['zone'] == 'Battlefield' and _field_payoff(obj, {'damage', 'death'}, seat):
            return True
    return False


@dataclass(slots=True)
class _Witness:
    event: dict
    choice: dict
    alternatives: list
    victim: int | None = None

    def _throwaway(self, raw, seq):
        field, public_zones, players, life = _public(raw)
        victim = self.victim
        if victim in field:
            return None
        if public_zones.get(victim, (None,))[0] != 'Graveyard':
            return None
        public_zones.pop(victim, None)
        for alternative, (alt_field, alt_zones, alt_players, alt_life) in self.alternatives:
            if victim not in alt_field:
                continue
            rest = {k: v for k, v in alt_field.items() if k != victim}
            if field == rest and public_zones == alt_zones and players == alt_players and life == alt_life:
                # The opening private hand and public board have already been
                # screened for a visible payoff from marked damage or a death.
                return dict(self.event, evidence_seq=seq, alternative=alternative,
                            reason='The creature died in combat. The legal alternative preserved it with the same public exchange.')
        return None

    def advance(self, raw, actions, seq):
        if raw['turn'] != self.event['turn'] or not _quiet(raw):
            return True, None
        if raw.get('outcome'):
            seat = self.event['seat']
            enemy = 'P1' if seat == 'P0' else 'P0'
            player = raw['players'][int(seat[1])]
            if (self.victim is None and raw['outcome'] == {'Winner': enemy}
                    and raw['step'] in ('Blockers', 'FirstStrikeDamage', 'CombatDamage')
                    and (player['life'] <= 0 or player.get('poison_counters', 0) >= 10)):
                alternative, outcome = self.alternatives[0]
                return True, dict(self.event, evidence_seq=seq, alternative=alternative,
                                  alternative_life=outcome[-1][int(seat[1])],
                                  reason='Combat was lethal. Adding a legal block survived the same combat.')
            return True, None
        if raw['step'] in _END:
            event = None if self.victim is None else self._throwaway(raw, seq)
            return True, event
        for action in actions:
            kind = action['kind']
            if kind not in _ADMITTED or (kind == 'Block' and self.choice['kind'] != 'Attack'):
                return True, None
        return False, None


class CombatBlunders:
    """Observe the accepted real line and compare it with a legal native branch."""

    def __init__(self):
        self._candidate = None
        self._watch = []

    def _blocked_lethal(self, raw, game, event, choice, objects):
        blocks = [a for a in raw['actions'] if a['kind'] == 'Block']
        if choice != _FINISH_BLOCK or not blocks:
            return None
        seat = raw['actor']
        player = raw['players'][int(seat[1])]
        blocked = {attacker for _, attacker in raw['blocks']}
        threatened = [a['card'] for a in raw['attack_declarations']
                      if a['defender'] == {'Player': seat}]
        threatened = [oid for oid in threatened if oid in objects
                      and (oid not in blocked or objects[oid].get('keywords', 0) & 256)]
        if (sum(_hit(objects[oid]) for oid in threatened) < player['life']
                and player.get('poison_counters', 0) < 8):
            return None
        damage = {oid: _hit(objects[oid]) for oid in threatened}
        for block in sorted(blocks, key=lambda a: -damage.get(a['attacker'], 0))[:3]:
            contender = [block, _FINISH_BLOCK]
            result = _branch(game, raw, contender)
            if result is not None:
                blocker = objects[block['blocker']]
                return _Witness(dict(event, kind='fail_to_block_lethal', card=blocker['name']),
                                choice, [(contender, result)])
        return None

    def _throwaway(self, raw, game, event, choice, objects):
        kind = choice['kind']
        if kind == 'Attack' and raw['decision'] == 'attackers' and not raw['attack_declarations']:
            victim = objects.get(choice['card'])
            if (not victim or not any(obj['controller'] != raw['actor'] and obj['kinds'] & 1
                                     and not obj['tapped'] and _could_kill(obj, victim)
                                     for obj in objects.values())):
                return None
            alternatives = [[_FINISH_ATTACK]]
        elif kind == 'Block' and raw['decision'] == 'blockers' and not raw['blocks']:
            victim = objects.get(choice['blocker'])
            attacker = objects.get(choice['attacker'])
            if not victim or not attacker or not _could_kill(attacker, victim):
                return None
            alternatives = [[_FINISH_BLOCK]]
            alternatives.extend([a, _FINISH_BLOCK] for a in raw['actions'] if a['kind'] == 'Block'
                                and a['attacker'] == choice['attacker'] and a != choice
                                and a['blocker'] in objects and not _could_kill(attacker, objects[a['blocker']]))
        else:
            return None
        # Take at most three cheap counterfactuals and skip boards whose
        # visible own cards could reward dying or creating marked damage.
        if _eligible_followup(raw, raw['actor'], victim['id']):
            return None
        if _field_payoff(victim, {'damage', 'death'}, raw['actor']) or _harmful_body(victim):
            return None
        verified = [(alt, result) for alt in alternatives[:3]
                    if (result := _branch(game, raw, alt)) is not None]
        if verified:
            return _Witness(dict(event, kind='throw_away_creature', card=victim['name'],
                                 target={'Card': victim['id']}), choice, verified, victim['id'])
        return None

    def prepare(self, raw, *, source, actions, seq, native_game):
        if (native_game is None or source != 'policy' or len(actions) != 1
                or actions[0]['kind'] not in ('Attack', 'Block', 'FinishBlockers')
                or raw['decision'] not in ('attackers', 'blockers') or not _quiet(raw)):
            return
        choice = actions[0]
        objects = _objects(raw)
        event = dict(seat=raw['actor'], turn=raw['turn'], step=raw['step'], seq=seq, commit_seq=seq)
        if choice['kind'] == 'FinishBlockers':
            witness = self._blocked_lethal(raw, native_game, event, choice, objects)
        else:
            witness = self._throwaway(raw, native_game, event, choice, objects)
        if witness is not None:
            self._candidate = witness

    def advance(self, raw, *, source, actions, seq):
        events, pending = [], []
        for watch in self._watch:
            done, event = watch.advance(raw, actions, seq)
            if event is not None:
                events.append(event)
            if not done:
                pending.append(watch)
        witness = self._candidate
        if (witness is not None and witness.event['seq'] == seq and source == 'policy'
                and len(actions) == 1 and actions[0] == witness.choice):
            pending.append(witness)
        self._candidate = None
        self._watch = pending
        return events
