"""Replay a fixed private reveal in every Hartford arm and save exact packed inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from patchwork_automaton.backends.rustmage import _plain
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.replay import decklist_features
from patchwork_automaton.replay.hartford_native_features import catalog, pack
from patchwork_automaton.replay.native_playback import VerifiedEncoder, library_path
from patchwork_automaton.replay.tactical_learning import actor_view
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game

SEED = 17
LEARNER_HAND = ('Swamp', 'Deep-Cavern Bat', 'Deadly Cover-Up', 'Island', 'Sear', 'Jeskai Revelation', 'Stock Up')
OTHER_HAND = ('Requiting Hex', 'Spell Snare', 'Dream Beavers', 'Spyglass Siren', 'Swamp', 'Island', 'Gloomlake Verge')
SUBSTITUTION = 'Shoot the Sheriff'
# Each turn plays one land and sends no attackers. The second learner turn
# resolves Deep-Cavern Bat, targets P1, then declines the optional exile.
QUIET_TURN = ('Pass',) * 4 + ('FinishAttackers',) + ('Pass',) * 8
PREFIX = (
    'Keep', 'Keep', 'FinishOpeningHand', 'FinishOpeningHand',
    'Pass', 'Pass', 'PlaySwamp', *QUIET_TURN,
    'Pass', 'Pass', 'Pass', 'Pass', 'PlayIsland', *QUIET_TURN,
    'Pass', 'Pass', 'Pass', 'Pass', 'PlayIsland', 'AnnounceCast', 'AutoPayMana',
    'Pass', 'Pass', 'ChooseTarget', 'Pass', 'Pass', 'DeclineExile',
)
REVEAL = len(PREFIX) - 1
STAGES = {0: 'mulligan', REVEAL - 2: 'learner_before_reveal', REVEAL - 1: 'before_reveal',
          REVEAL: 'after_reveal', REVEAL + 1: 'next_decision'}


def fixed_deals(runtime):
    decks = [[r['name'] for r in HARTFORD_DECKS[k]['mainboard'] for _ in range(r['quantity'])]
             for k in ('four-color-control', 'dimir-midrange')]
    decks[0][decks[0].index('Duress')] = 'Deep-Cavern Bat'
    decks, hand_slots = place_hands(runtime, decks, (LEARNER_HAND, OTHER_HAND))
    alternate = [d.copy() for d in decks]
    alternate[1][hand_slots[1][0]] = SUBSTITUTION
    return decks, alternate


def place_hands(runtime, decks, hands):
    # Object IDs serve only to construct this fixed deal outside the model.
    decks = [d.copy() for d in decks]
    hand_slots = []
    with open_game(runtime, Setup(SEED, 'P0', decks, [], {})) as (game, _):
        for seat, hand in enumerate(hands):
            viewer = f'P{seat}'
            slots = sorted(o['id'] - 60 * seat for o in game.observe(viewer)['objects']
                           if o['zone'] == 'Hand' and o['owner'] == viewer)
            remaining = list(decks[seat])
            for name in hand:
                remaining.remove(name)
            placed = dict(zip(slots, hand, strict=True))
            it = iter(remaining)
            decks[seat] = [placed[i] if i in placed else next(it) for i in range(60)]
            hand_slots.append(slots)
    return decks, hand_slots


def action(raw, kind):
    if kind == 'AutoPayMana':
        return AUTO_PAY
    targets = {'PlaySwamp': ('PlayLand', 'Swamp'), 'PlayIsland': ('PlayLand', 'Island'),
               'AnnounceCast': ('AnnounceCast', 'Deep-Cavern Bat')}
    if kind in targets:
        move, name = targets[kind]
        ids = {o['id'] for o in raw['objects'] if o['name'] == name}
        actions = [a for a in raw['actions'] if a['kind'] == move and a['card'] in ids]
    elif kind == 'DeclineExile':
        actions = [a for a in raw['actions'] if a['kind'] == 'ChooseHandCard' and a['object'] is None]
    else:
        actions = [a for a in raw['actions'] if a['kind'] == kind]
    if len(actions) != 1:
        raise ValueError(f'Expected one {kind} in the fixture at revision {raw["revision"]}')
    return actions[0]


def fingerprint(arrays):
    digest = hashlib.sha256()
    for k, value in sorted(arrays.items()):
        digest.update(json.dumps([k, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def replay(root, runtime, encoder, decks, variant):
    mode = encoder.visibility_mode
    decisions, stages = [], {}
    with open_game(runtime, Setup(SEED, 'P0', decks, [], {}), visibility_mode=mode) as (game, raw):
        for i in range(len(PREFIX) + 1):
            view, forced = actor_view(raw)
            if forced is not None:
                raise ValueError('Unexpected forced combat action')
            result = encoder.encode(view)
            arrays = pack([result.arrays['_compact']])
            signature = fingerprint(arrays)
            moves = _plain(result.actions)
            decisions.append(dict(actor=raw['actor'], inputs=signature, actions=moves))
            if i in STAGES:
                stage = STAGES[i]
                summaries = {p: game.observe(p)['decklist_visibility'] for p in ('P0', 'P1')}
                inspected = {}
                for viewer in ('P0', 'P1'):
                    choice = game.observe(viewer).get('hand_choice') or {}
                    inspected[viewer] = [o['card'] for o in choice.get('inspected_cards') or []]
                    if inspected[viewer] and (
                            choice['kind'] != 'LookMayExileUntilSourceLeaves' or
                            (choice['actor'], choice['victim']) != ('P0', 'P1')):
                        raise ValueError('Expected the learner to look privately at the opposing hand')
                file = f'{variant}-{mode}-{stage}.npz'
                np.savez_compressed(root / file, **arrays)
                with np.load(root / file, allow_pickle=False) as restored:
                    if fingerprint(restored) != signature:
                        raise ValueError('Packed replay differs after reload')
                stages[stage] = dict(actor=raw['actor'], revision=raw['revision'], seats=summaries,
                                     inspected=inspected, actions=moves, inputs=signature, file=file)
            if i < len(PREFIX):
                raw = apply_action(game, raw, action(raw, PREFIX[i]))
    return dict(stages=stages, decisions=decisions)


def verify(result):
    for mode, statuses in decklist_features.ARM_STATUS.items():
        left, right = (result[v][mode] for v in ('original', 'substitution'))
        for before, after in zip(left['decisions'][:REVEAL], right['decisions'][:REVEAL], strict=True):
            if before['actor'] != 'P0':
                continue
            if before['actions'] != after['actions'] or (before['inputs'] == after['inputs']) != (mode != 'B'):
                raise ValueError(f'Pre-reveal learner input or action mismatch for {mode}')
        for variant, report in (('original', left), ('substitution', right)):
            stages = report['stages']
            for seat in ('P0', 'P1'):
                opening = stages['mulligan']['seats'][seat]
                for stage in stages.values():
                    summary = stage['seats'][seat]
                    if tuple(summary[k]['status'] for k in ('own', 'opponent')) != statuses:
                        raise ValueError('Unexpected seat visibility')
                    for side, status in zip(('own','opponent'), statuses):
                        if status == 'hidden' and summary[side]['cards']:
                            raise ValueError('Hidden side leaked a registration')
                        if status == 'complete' and (summary[side] != opening[side] or
                                sum(n for _, n in summary[side]['cards']) != 60):
                            raise ValueError('Starting list drifted')
            hidden = SUBSTITUTION if variant == 'substitution' else OTHER_HAND[0]
            # P1 played its Island, and drew Hidden Lair. The land draw is
            # inspected even though it is ineligible for the Bat's nonland exile.
            expected_hand = Counter((hidden, *OTHER_HAND[1:], 'Hidden Lair'))
            expected_hand.subtract(['Island'])
            for name, stage in stages.items():
                inspected = stage['inspected']
                expected = +expected_hand if name == 'after_reveal' else Counter()
                if Counter(inspected['P0']) != expected or inspected['P1']:
                    raise ValueError('Engine inspection was not private and transient')
            if mode == 'C':
                if stages['mulligan']['seats']['P0']['opponent']['cards']:
                    raise ValueError('Learner acquired opponent cards at the mulligan')
                if stages['before_reveal']['seats']['P0']['opponent']['cards'] != [['Island', 1]]:
                    raise ValueError('Only the publicly played land is known before the look')
                expected_hand.update(['Island'])
                for stage in ('after_reveal', 'next_decision'):
                    if dict(stages[stage]['seats']['P0']['opponent']['cards']) != dict(expected_hand):
                        raise ValueError('Private look missing from learner history')
                if (stages['before_reveal']['seats']['P1']['opponent'] !=
                        stages['after_reveal']['seats']['P1']['opponent']):
                    raise ValueError('Private inspection changed the other viewer’s opponent history')


def run(runtime, output):
    runtime = runtime.resolve(strict=True)
    os.environ.setdefault('PATCHWORK_NATIVE_ENCODER_LIBRARY', str(runtime / 'libpatchwork_replay_converter.so'))
    if library_path() != runtime / 'libpatchwork_replay_converter.so':
        raise ValueError('Use the converter from the selected runtime')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    deals = fixed_deals(runtime)
    cards = catalog({name for decks in deals for deck in decks for name in deck})
    results = {'original': {}, 'substitution': {}}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / 'replay'
        root.mkdir()
        for mode in decklist_features.ARM_STATUS:
            encoder = VerifiedEncoder(cards, visibility_mode=mode)
            for variant, decks in zip(results, deals, strict=True):
                results[variant][mode] = replay(root, runtime, encoder, decks, variant)
        verify(results)
        (root / 'replay.json').write_text(json.dumps(dict(schema=1, seed=SEED, cards=cards,
            runtime=json.loads((runtime / 'runtime-pin.json').read_text()), results=results), indent=2) + '\n')
        root.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.runtime, args.output)
    print(f'Verified both fixed deals in all four arms. Inputs saved in {args.output}')
