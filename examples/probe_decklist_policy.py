"""Measure a Hartford checkpoint's mulligan and creature-commitment choices on matched deals."""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from examples.verify_decklist_visibility import SEED, place_hands
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.replay.tactical_learning import actor_view, load_actor
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game

OWN = ('Swamp', 'Duress', 'Island', 'Spyglass Siren', 'Dream Beavers', 'Spell Snare', 'Bitter Triumph')
OPPONENT = ('Pest Control', 'Duress', 'Swamp', 'Island', 'Stock Up', 'Sear', 'Shattered Sanctum')
TEMPERATURE = .5
LANDS = {'Swamp', 'Island', 'Watery Grave', 'Gloomlake Verge', 'Hidden Lair', 'Restless Reef', 'Soulstone Sanctuary'}


def registrations(deck_id):
    return [r['name'] for r in HARTFORD_DECKS[deck_id]['mainboard'] for _ in range(r['quantity'])]


def variants(runtime):
    own = registrations('dimir-midrange')
    own[own.index('Shoot the Sheriff')] = 'Duress'
    for extra in ('Requiting Hex', 'Shoot the Sheriff'):
        own[own.index('Watery Grave')] = extra
    opposing = registrations('four-color-control')
    decks, slots = place_hands(runtime, [own, opposing], (OWN, OPPONENT))
    for i in range(2):
        for j in range(2):
            pair = [deck.copy() for deck in decks]
            if i:
                # Keep the exact opening hand and change the land count by four.
                for name in ('Enduring Curiosity', 'Kaito, Bane of Nightmares', 'Floodpits Drowner', 'Dream Beavers'):
                    slot = next(k for k, n in enumerate(pair[0]) if n == name and k not in slots[0])
                    pair[0][slot] = 'Swamp'
            if j:
                pair[1][slots[1][0]] = 'Firebending Lesson'
            yield pair, sum(n in LANDS for n in pair[0]), j == 0


def hand_object(raw, action):
    card = action.get('card', action.get('object', {}).get('card'))
    return next((o['name'] for o in raw['objects'] if o['id'] == card), None)


def choose(raw, kind, name=None):
    return next(a for a in raw['actions'] if a['kind'] == kind and
                (name is None or hand_object(raw, a) == name))


def scores(policy, raw):
    from patchwork_automaton.replay.hartford_native_features import pack
    from patchwork_automaton.replay.hartford_native_model import TensorStore
    view, _ = actor_view(raw)
    encoded = policy.encoder.encode(view)
    data = TensorStore(pack([encoded.arrays['_compact']])).batch(np.array([0], np.int32))
    logits = policy.model.actor(data, training=False).numpy()
    probs = np.exp((logits - max(logits)) / TEMPERATURE)
    probs /= probs.sum()
    return [(a, float(p)) for a, p in zip(encoded.actions, probs, strict=True)]


def land_scores(lands):
    # A bounded target rewards making land drops without flooding. A player
    # bottoms one card before seeing the next two draws on a London mulligan.
    def chance(total, good, draws, k):
        return comb(good, k) * comb(total - good, draws - k) / comb(total, draws)

    def value(kept, unseen_lands):
        return sum(chance(53, unseen_lands, 2, k) for k in range(3) if 3 <= kept + k <= 4)

    redraw = sum(chance(60, lands, 7, h) * max(value(kept, lands - h)
                 for kept in (h, h - 1) if 0 <= kept <= 6) for h in range(8))
    return {'Keep': value(2, lands - 2), 'Mulligan': redraw}


def probe(policy, runtime):
    mode = policy.encoder.visibility_mode
    deals = list(variants(runtime))
    land_totals = sorted({lands for _, lands, _ in deals})
    result = []
    for decks, lands, sweeper in deals:
        with open_game(runtime, Setup(SEED, 'P0', decks, [], {}), visibility_mode=mode) as (game, raw):
            # The experiment forces exactly the same hand in both equally
            # weighted registrations, so that hand does not update the prior.
            compatible = land_totals if mode == 'Control' else [lands]
            values = {k: float(np.mean([land_scores(n)[k] for n in compatible])) for k in ('Keep', 'Mulligan')}
            accepted = [k for k,v in values.items() if v == max(values.values())]
            opening = dict(probability={a['kind']:p for a,p in scores(policy, raw)}, land_objective=values,
                           accepted=accepted)
            opening['accepted_probability'] = sum(opening['probability'][k] for k in accepted)
            commit = {}
            revealed = False
            for _ in range(160):
                if raw['outcome'] is not None or raw['turn'] > 3:
                    break
                main = (raw['actor'] == raw['active'] == 'P0' and raw['step'] == 'Main1'
                        and raw['decision'] == 'priority')
                actions = raw['actions']
                if raw['actor'] == raw['active'] == 'P1' and any(a['kind'] == 'PlayLand' for a in actions):
                    move = choose(raw, 'PlayLand', 'Swamp')
                elif main and any(a['kind'] == 'PlayLand' for a in actions):
                    desired_land = 'Swamp' if raw['turn'] == 1 else 'Island'
                    move = choose(raw, 'PlayLand', desired_land)
                elif main and raw['turn'] == 3 and (not commit or revealed) and any(
                        a['kind'] == 'AnnounceCast' and hand_object(raw, a) == 'Spyglass Siren' for a in actions):
                    stage = 'after_reveal' if 'before_reveal' in commit else 'before_reveal'
                    offered = scores(policy, raw)
                    commit[stage] = dict(cast_spyglass_siren=sum(p for a,p in offered if a['kind'] == 'AnnounceCast'
                        and hand_object(raw, a) == 'Spyglass Siren'),
                        pass_priority=sum(p for a,p in offered if a['kind'] == 'Pass'),
                        opponent_view=raw['decklist_visibility']['opponent'])
                    if stage == 'after_reveal':
                        break
                    move = choose(raw, 'AnnounceCast', 'Duress')
                elif raw['decision'] == 'pay_costs':
                    move = AUTO_PAY
                elif raw['decision'] == 'revealed_discard':
                    move = choose(raw, 'ChooseRevealedDiscard', 'Duress')
                    revealed = True
                else:
                    kinds = ('Keep','FinishOpeningHand','ChooseTarget','FinishTargets','Pass','FinishAttackers','FinishBlockers')
                    move = next(a for k in kinds for a in actions if a['kind'] == k)
                raw = apply_action(game, raw, move)
            if set(commit) != {'before_reveal','after_reveal'}:
                raise ValueError('Fixture did not reach both creature-commitment choices')
            result.append(dict(lands=lands, pest_control=sweeper, opening=opening, commitment=commit))
    changes = {(v['lands'], v['pest_control']): v['commitment']['after_reveal']['cast_spyglass_siren']
               - v['commitment']['before_reveal']['cast_spyglass_siren'] for v in result}
    return dict(visibility_mode=mode, temperature=TEMPERATURE, reveal_effect_by_land_count={
        lands: changes[lands, True] - changes[lands, False] for lands in land_totals}, land_objective='probability of three or four lands among kept cards and the first two draws on the play, with one redraw',
                commitment_metric='probability of casting Spyglass Siren, which remains legal; the paired reveal effect subtracts the change in the no-Pest-Control deal', variants=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('--policy-sha256', required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    actor = load_actor(args.policy, args.policy_sha256, args.runtime.resolve(), verify_encoder=True)
    if not actor.encoder.visibility_mode:
        parser.error('A decklist checkpoint is required')
    result = probe(actor, args.runtime.resolve())
    result['policy_sha256'] = args.policy_sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
