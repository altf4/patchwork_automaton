"""Deterministic, observation-only teachers for the ten registered Hartford decks.

These are intentionally small scripted baselines, not expert or search agents.
They share StandardAggro's legal payment/domain handling, but add explicit deck
plans, defensive combat, stack interaction, and targets for the wider card pool.
The original three-deck StandardAggro and its experiment protocols are unchanged.
Combat uses current public power/toughness and printed keyword traits; it is a
one-blocker approximation, not a rules-complete combat evaluator.
"""
from dataclasses import replace
import json
from types import MappingProxyType

from ..core import Response
from ..errors import UnsupportedInteraction
from ..neural.card_traits import FACTS, FEATURE_NAMES, traits_for
from .standard import (BASICS, CASTS, FETCHES, PRODUCES, PUMPS, REMOVAL,
                       StandardAggro, _creature, _name)
from .standard_decks import HARTFORD_DECKS


# Order within each plan is an explicit deployment preference, not card strength.
PROFILES = MappingProxyType({
    'mono-green-landfall': (('Forest',), 'aggro',
        ('Llanowar Elves', "Sazh's Chocobo", 'Mossborn Hydra', 'Icetill Explorer', 'Earthbender Ascension')),
    'izzet-prowess': (('Island', 'Mountain'), 'aggro',
        ('Slickshot Show-Off', 'Drake Hatcher', 'Elusive Otter // Grove\'s Bounty', 'Balmor, Battlemage Captain')),
    'bw-lifegain': (('Plains', 'Swamp'), 'value',
        ('Hinterland Sanctifier', 'Case of the Uneaten Feast', 'Amalia Benavides Aguirre', 'Starscape Cleric', 'Lunar Convocation')),
    'dimir-midrange': (('Island', 'Swamp'), 'value',
        ('Spyglass Siren', 'Dream Beavers', 'Enduring Curiosity', 'Kaito, Bane of Nightmares', 'Floodpits Drowner')),
    'four-color-control': (('Island', 'Plains', 'Swamp', 'Mountain'), 'control',
        ('Tablet of Discovery', 'Stock Up', 'Together as One', 'Jeskai Revelation')),
    'jund-sacrifice': (('Swamp', 'Forest', 'Mountain'), 'value',
        ('Greedy Freebooter', 'Gene Pollinator', 'Biotech Specialist', 'The Sackville-Bagginses', 'Obsessive Pursuit', 'Umbral Collar Zealot')),
    'izzet-spellementals': (('Island', 'Mountain'), 'value',
        ('Opt', 'Sleight of Hand', 'Eddymurk Crab', 'Sunderflock', 'Hearth Elemental // Stoke Genius')),
    'jeskai-artifacts': (('Plains', 'Island', 'Mountain'), 'control',
        ('The Mind Stone', 'Simulacrum Synthesizer', 'Cryogen Relic', 'Repurposing Bay', 'United Battlefront')),
    'mardu-discard': (('Swamp', 'Mountain', 'Plains'), 'aggro',
        ('Marauding Mako', 'Moonshadow', 'Bloodghast', 'Dark Matter Manipulator', 'Cool but Rude', 'Hardened Academic')),
    'bant-airbending': (('Forest', 'Island', 'Plains'), 'value',
        ('Llanowar Elves', 'Bramble Familiar // Fetch Quest', 'Doc Aurlock, Grizzled Genius', 'Interdimensional Web Watch', 'Aang, Swift Savior // Aang and La, Ocean\'s Fury', 'Appa, Steadfast Guardian')),
})
if set(PROFILES) != set(HARTFORD_DECKS):
    raise RuntimeError('Hartford teacher profiles must exactly cover the registered ten decks')

COUNTERS = frozenset(('Spell Snare', 'Spell Pierce', 'We Say Thee Nay!', 'Get Out'))
HARMFUL = REMOVAL | frozenset((
    'Requiting Hex', 'Shoot the Sheriff', 'Strategic Betrayal', 'Duress',
    'Firebending Lesson', 'Sear', 'Inevitable Defeat', 'Torch the Tower',
    'Burst Lightning', 'Traumatic Critique', 'Impractical Joke', 'Prismari Charm',
    'Perilous Snare', 'Solitary Cell', 'White Auracite', 'Floodpits Drowner',
    'Tishana\'s Tidebinder', 'Jeskai Revelation', 'Braided Net // Braided Quipu',
    'Spring-Loaded Sawblades // Bladewheel Chariot', 'Kaito, Bane of Nightmares'))
REMOVAL_ONLY = REMOVAL | frozenset(('Requiting Hex', 'Shoot the Sheriff'))
SWEEPERS = frozenset(('Pest Control', 'Deadly Cover-Up'))
DAMAGE = frozenset(('Firebending Lesson', 'Sear', 'Inevitable Defeat', 'Burst Lightning',
                    'Torch the Tower', 'Traumatic Critique', 'Impractical Joke',
                    'Burn Together', 'Together as One', 'Jeskai Revelation', 'Prismari Charm'))
BLINK = frozenset(('Airbender Ascension', 'Appa, Steadfast Guardian',
                  'Aang, Swift Savior // Aang and La, Ocean\'s Fury', 'Way of the Paradox'))
EXTRA_CASTS = frozenset(('AnnounceAirbend', 'AnnounceGrantedFlashback', 'AnnounceExileFree',
    'AnnounceFreeFromPermission', 'AnnounceFreeCounterGraveyard', 'AnnounceFreeGraveyardPermanent',
    'AnnounceHarmonize', 'AnnounceMayhem', 'AnnounceCounterGraveyard'))
# All these named abilities consume mana, tap, sacrifice, or a planeswalker use.
# The engine remains the authority for affordability, targets and once/turn rules.
ACTIVATED = frozenset(('Kaito, Bane of Nightmares', 'Liliana the Faultless', 'Jace',
    'Repurposing Bay', 'Cryogen Relic', 'The Mind Stone', 'Pinnacle Starcage',
    'The Enigma Jewel // Locus of Enlightenment', 'Braided Net // Braided Quipu',
    'Spring-Loaded Sawblades // Bladewheel Chariot', 'Floodpits Drowner',
    'Umbral Collar Zealot', 'Obsessive Pursuit', 'The Sackville-Bagginses',
    'Fomori Vault', 'Lunar Convocation'))
_FEATURE = {n: i for i, n in enumerate(FEATURE_NAMES)}


def _has(obj, feature):
    return bool(obj and traits_for(_name(obj))[_FEATURE[feature]])


def _power(obj):
    return max(0, int(obj.properties.get('power') or 0)) if obj else 0


def _toughness(obj):
    return max(0, int(obj.properties.get('toughness') or 0)) if obj else 0


def _value(obj):
    if obj is None:
        return 0
    return FACTS.get(_name(obj), {}).get('mana_value', 0) + _power(obj) + _toughness(obj) / 2


def _object(objects, reference):
    # ObjectRef is {id, incarnation}; older finite actions carry a plain card ID.
    if hasattr(reference, 'get'):
        reference = reference.get('id', reference.get('card'))
    return objects.get(reference)


class HartfordBaseline(StandardAggro):
    """One legal-response policy instance per seat; no opponent-private inputs."""

    def __init__(self, deck_id):
        if deck_id not in PROFILES:
            raise ValueError('Unknown Hartford baseline deck: ' + str(deck_id))
        self.deck_id = deck_id
        self.basics, self.plan, self.deployment = PROFILES[deck_id]
        self._staged_turn = None
        self._staged_failed = set()
        self._staged_outcomes = set()
        self._staged_announcement = None

    def _basic_order(self, obs, basic):
        if basic not in self.basics:
            return (1, 0, str(basic))
        color = BASICS.index(basic)
        sources = sum(int((o.properties.get('entry_choice') or {}).get('BasicLandType') == basic
                         or traits_for(_name(o))[PRODUCES[color]] > 0)
            for o in obs.objects.values() if o.zone == 'battlefield' and o.controller == obs.actor)
        return (0, sources, self.basics.index(basic))

    @staticmethod
    def _enemy_stack(obs):
        return any(o.zone == 'stack' and o.controller != obs.actor for o in obs.objects.values())

    def _cast_allowed(self, obs, name):
        own = [o for o in obs.objects.values() if o.zone == 'battlefield' and o.controller == obs.actor and _creature(o)]
        enemy = [o for o in obs.objects.values() if o.zone == 'battlefield' and o.controller != obs.actor and _creature(o)]
        if name in COUNTERS:
            return self._enemy_stack(obs)
        if name in SWEEPERS:
            return len(enemy) >= max(2, len(own) + 1)
        if name in REMOVAL_ONLY:
            return bool(enemy)
        return super()._cast_allowed(obs, name)

    @staticmethod
    def _target_order(obs, objects, source, target):
        group = obs.native.get('targeting_group', 0)
        harmful = source in HARMFUL or source in COUNTERS or source in DAMAGE
        if source == 'Burn Together' and group == 0:
            harmful = False
        if source == 'Together as One' and group == 0:
            harmful = False
        if source in BLINK or source in PUMPS:
            harmful = False
        if 'Player' in target:
            friendly = target['Player'] == obs.actor.value
            # Drawing targets ourselves; damage and discard target the opponent.
            return (0 if friendly != harmful else 3, 0, 0)
        obj = _object(objects, target.get('Card', target.get('Object')))
        if obj is None:
            # Stack target references are legal, not visible hidden cards.
            return (0 if source in COUNTERS or source == 'Jeskai Revelation' else 1, 0, 0)
        friendly = obj.controller == obs.actor
        preferred = friendly != harmful
        ready = not obj.properties.get('tapped') and not obj.properties.get('summoning_sick')
        # Remove valuable opponents; buff an available attacker, or recover value.
        return (0 if preferred else 3, 0 if harmful or ready else 1, -_value(obj))

    def _cast_order(self, obj, name):
        priority = self.deployment.index(name) if name in self.deployment else len(self.deployment)
        # Main-deck engines precede generic affordable filler.
        return (priority, 0 if obj and _creature(obj) else 1,
                FACTS.get(name, {}).get('mana_value', 0), name)

    def choose(self, obs):
        from ..replay.runtime_227 import RUNTIME_SCHEMA

        if obs.backend != 'rustmage' or obs.decision is None or obs.native.get('schema') != RUNTIME_SCHEMA:
            return self._choose_script(obs)

        def with_options(view, options):
            decision = replace(view.decision, options=options)
            if hasattr(view,'_replace'):
                return view._replace(decision=decision)
            return replace(view,decision=decision)

        raw = obs.native
        turn = raw['turn']
        if self._staged_turn != turn:
            self._staged_turn = turn
            self._staged_failed.clear()
            self._staged_outcomes.clear()
            self._staged_announcement = None
        outcome = raw.get('last_attempt_outcome') or {}
        if outcome.get('player') == raw['actor'] and outcome.get('turn') == turn:
            key = (outcome.get('attempt_id'), outcome.get('outcome'))
            if key not in self._staged_outcomes:
                self._staged_outcomes.add(key)
                if outcome.get('outcome') == 'failed' and self._staged_announcement is not None:
                    source = outcome.get('source') or {}
                    card, ability, signature = self._staged_announcement
                    if (card,ability) == (source.get('card'),outcome.get('ability')):
                        self._staged_failed.add(signature)
        options = obs.decision.options
        signature = lambda action: json.dumps(action,sort_keys=True,default=dict)
        if obs.decision.kind == 'priority' and self._staged_failed:
            retained = tuple(o for o in options if o.kind!='finite'
                             or signature(o.constraints['action']) not in self._staged_failed)
            if retained:
                obs = with_options(obs,retained)
        attempt = raw.get('attempt')
        if attempt and attempt.get('can_submit'):
            # Submit only reports the status of concrete selections. It does
            # not make a missing payment, material choice, or Finish action.
            continuation = tuple(o for o in obs.decision.options if o.kind!='finite'
                                 or o.constraints['action']['kind'] not in ('Concede','SubmitAttempt','ResetCostSelection'))
            if continuation:
                obs = with_options(obs,continuation)
            elif outcome.get('outcome')=='incomplete' and outcome.get('attempt_id')==attempt['attempt_id']:
                reset = next((o for o in obs.decision.options if o.kind=='finite'
                              and o.constraints['action']['kind']=='ResetCostSelection'),None)
                if reset is None:
                    raise UnsupportedInteraction('Incomplete staged payment has no offered continuation')
                return Response(reset.id)
        # PR 687's largest legal X is no longer an affordable X. The script
        # estimates capacity from the actor's current pool and ready lands.
        x = next((o for o in options if o.id == 'domain:x_choice'), None)
        if x is not None:
            actor = raw['actor']
            source = (raw.get('attempt') or {}).get('source') or {}
            obj = next((o for o in raw['objects'] if o['id']==source.get('card')), {})
            fixed = FACTS.get(obj.get('card'),{}).get('mana_value',0)
            ready = sum(o['zone']=='Battlefield' and o['controller']==actor and not o['tapped']
                        and bool(o['kinds'] & 2) for o in raw['objects'])
            target = max(0, sum(raw['players'][int(actor[1])]['mana'])+ready-fixed)
            values = [max(i['minimum'],min(target,i['maximum'])) for i in x.constraints['intervals']]
            return Response(x.id,min(values,key=lambda value:(abs(value-target),value)))
        result = self._choose_script(obs)
        if obs.decision.kind == 'priority':
            option = next(o for o in obs.decision.options if o.id == result.option)
            action = option.constraints['action'] if option.kind == 'finite' else {}
            if action.get('kind','').startswith('Announce'):
                source = action.get('card', action.get('object',action.get('source')))
                card = source.get('card') if hasattr(source,'get') else source
                self._staged_announcement = card,action.get('ability'),signature(action)
        return result

    def _choose_script(self, obs):
        if obs.backend != 'rustmage' or obs.decision is None:
            return super().choose(obs)
        objects = {int(h.value): o for h, o in obs.objects.items()}
        finite = [(o, o.constraints['action']) for o in obs.decision.options if o.kind == 'finite']
        pending = obs.native.get('announcing') or obs.native.get('resolving') or {}
        source = pending.get('source_card') or (pending.get('source') or {}).get('card','')

        if obs.decision.kind == 'priority':
            main = obs.active_player == obs.actor and obs.phase in ('precombat_main', 'postcombat_main') and not obs.native.get('stack') and not any(o.zone == 'stack' for o in objects.values())
            # Preserve universal land/fetch priority and completable mana handling.
            if any(a['kind'] == 'PlayLand' or (a['kind'] in ('AnnounceActivate', 'Activate', 'BeginActivate') and _name(objects.get(a.get('card'))) in FETCHES and a.get('ability') == 0) for _, a in finite):
                return super().choose(obs)
            casts = []
            for option, action in finite:
                if action['kind'] not in CASTS | EXTRA_CASTS:
                    continue
                obj = objects.get(action.get('card')) or _object(objects, action.get('object'))
                name = self._spell_name(action, obj)
                allowed = self._cast_allowed(obs, name)
                reactive = self._enemy_stack(obs) and name in COUNTERS
                if allowed and (main or reactive or action['kind'] == 'CastExiledDuringResolution'):
                    casts.append((self._cast_order(obj, name), option))
            if casts:
                return Response(min(casts, key=lambda x: x[0])[1].id)
            if main:
                abilities = [(o, a) for o, a in finite if a['kind'] in ('AnnounceActivate', 'Activate', 'BeginActivate') and _name(objects.get(a.get('card'))) in ACTIVATED]
                if abilities:
                    return Response(min(abilities, key=lambda x: (x[1].get('ability', 0), x[0].id))[0].id)

        if obs.decision.kind == 'attackers':
            enemies = [o for o in objects.values() if o.zone == 'battlefield' and o.controller != obs.actor and _creature(o) and not o.properties.get('tapped') and not _has(o, 'keyword.cant_block')]
            attacks = []
            for option, action in finite:
                if action['kind'] not in ('Attack', 'AttackPlaneswalker', 'AttackBattle'):
                    continue
                obj = objects.get(action.get('card'))
                if obj is None or not _power(obj):
                    continue
                blockers = [b for b in enemies if not _has(obj, 'keyword.flying') or _has(b, 'keyword.flying') or _has(b, 'keyword.reach')]
                safe = _has(obj, 'keyword.cant_be_blocked') or not blockers or all(_power(b) < _toughness(obj) and not _has(b, 'keyword.deathtouch') for b in blockers)
                trade = self.plan == 'aggro' and all(_power(obj) >= _toughness(b) and _value(obj) <= _value(b) for b in blockers)
                if safe or trade:
                    attacks.append((0 if action['kind'] == 'Attack' else 1, -_power(obj), option))
            if attacks:
                return Response(min(attacks, key=lambda x: x[:2])[2].id)
            finish = next((o for o, a in finite if a['kind'] == 'FinishAttackers'), None)
            if finish:
                return Response(finish.id)

        if obs.decision.kind == 'blockers':
            blocks = []
            life = next((p.life for p in obs.players if p.id == obs.actor), 20)
            for option, action in finite:
                if action['kind'] != 'Block':
                    continue
                blocker, attacker = objects.get(action['blocker']), objects.get(action['attacker'])
                if blocker is None or attacker is None:
                    continue
                survives = _toughness(blocker) > _power(attacker) and not _has(attacker, 'keyword.deathtouch')
                kills = _power(blocker) >= _toughness(attacker) or _has(blocker, 'keyword.deathtouch')
                if survives or kills and _value(blocker) <= _value(attacker) or _power(attacker) >= (life or 0):
                    blocks.append((0 if survives else 1, -_value(attacker), _value(blocker), option))
            if blocks:
                return Response(min(blocks, key=lambda x: x[:3])[3].id)

        hand_choices = [(o, a) for o, a in finite if a['kind'] == 'ChooseHandCard' and a.get('object') is not None]
        hand_kind = (obs.native.get('hand_choice') or {}).get('kind')
        if hand_choices and hand_kind in ('DeployCreatures', 'Behold'):
            # Deploy the largest free creature; behold a public permanent before
            # revealing a private card. Neither is a discard cost.
            def hand_order(row):
                obj = _object(objects, row[1]['object'])
                return (int(hand_kind == 'Behold' and obj is not None and obj.zone != 'battlefield'), -_value(obj), row[0].id)
            return Response(min(hand_choices, key=hand_order)[0].id)
        # Costs sacrifice/discard our expendable card; enemy discard removes value.
        cost_kinds = {'ChooseAdditionalCost', 'PayCasualty', 'PayBlight', 'ChooseRevealedDiscard'}
        if hand_kind in ('RevealSubset', 'DiscardRevealed', 'ExileRevealedOrCreature', 'ExileRevealedLinked'):
            cost_kinds.add('ChooseHandCard')
        costs = [(o, a) for o, a in finite if a['kind'] in cost_kinds and a.get('object') is not None]
        if costs:
            def cost_order(row):
                obj = _object(objects, row[1]['object'])
                own = obj is not None and obj.controller == obs.actor
                # Recursive threats are useful discard/sacrifice material.
                recursive = _name(obj) in ('Bloodghast', 'Greedy Freebooter')
                return (0 if own and recursive else 1, _value(obj) if own else -_value(obj), row[0].id)
            return Response(min(costs, key=cost_order)[0].id)
        modes = [(o, a) for o, a in finite if a['kind'] == 'ChooseMode']
        if modes and source == 'Lively Dirge':
            return Response(max(modes, key=lambda x: x[1]['mode'])[0].id)
        if modes and source == 'Get Out':
            return Response(min(modes, key=lambda x: (x[1]['mode'] != 0, x[0].id))[0].id)
        returns = [(o, a) for o, a in finite if a['kind'] in ('SelectGraveyardReturn', 'PutHandCreature', 'PutHandPermanent')]
        if returns:
            return Response(max(returns, key=lambda x: _value(_object(objects, x[1].get('object'))))[0].id)
        try:
            return super().choose(obs)
        except UnsupportedInteraction:
            # Preserve every response the original policy could produce,
            # including other mandatory choices. Only its unanswered blockers
            # state gets a new fallback: a bad trade can still be mandatory
            # after the first menace blocker or another blocking requirement.
            if obs.decision.kind != 'blockers' or any(a['kind'] == 'FinishBlockers' for _, a in finite):
                raise
            required = [(o, a) for o, a in finite if a['kind'] == 'Block']
            if not required:
                raise
            return Response(min(required, key=lambda row:
                (_value(objects.get(row[1]['blocker'])),
                 -_value(objects.get(row[1]['attacker'])), row[0].id))[0].id)
