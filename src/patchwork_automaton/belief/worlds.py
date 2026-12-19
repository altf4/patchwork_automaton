"""Audit complete sampled worlds using public, anonymous validation prefixes.

No private label values are consulted. The optional example contains only a
public position. Supplied card constraints in a real search must come from
the observer's legitimately remembered information.
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .data import Corpus
from .sampler import (
    BeliefSampler,
    HiddenObject,
    Position,
    UnsupportedPosition,
    check_position,
)
from .schema import EXILE, FACE, HAND, read_json, save_json


def position_from_corpus(corp, f):
    event, _, count, slots, _ = corp.points[f]
    start = corp.eoffset[corp.games_for_frame[f]]
    events = corp.events[start : start + int(event) + 1].astype(np.int32)
    o = corp.ooffset[f]
    board = corp.objects[o : o + count].astype(np.int32)
    q = corp.qoffset[f]
    # Skip column zero, the private identity. Only public origin and type are
    # used. When an origin is missing, check_position rejects the whole frame.
    loc = corp.slots[q : q + slots, 1:]
    hidden = tuple(
        HiddenObject(f'observed-{j}', int(zone), int(origin))
        for j, (zone, origin) in enumerate(loc)
        if zone > HAND
    )
    return Position(events, board, hidden)


def dump_public(p, path):
    if p.known_hand or p.known_library or any(h.known or h.allowed for h in p.hidden):
        raise ValueError('Only unconditioned examples may be exported')
    save_json(
        path,
        dict(
            events=p.events.tolist(),
            board=p.board.tolist(),
            hidden=[dict(key=h.key, zone=h.zone, origin=h.origin) for h in p.hidden],
        ),
    )


def load_public(path):
    data = read_json(path)
    return Position(
        np.asarray(data['events'], dtype=np.int32),
        np.asarray(data['board'], dtype=np.int32).reshape(-1, 5),
        tuple(HiddenObject(**v) for v in data.get('hidden', [])),
    )


def audit(corp, sampler, directory, positions=24, draws=128):
    rng = np.random.default_rng(340)
    eligible = np.flatnonzero(corp.games[corp.games_for_frame, 2] == 1)
    count = corp.points[eligible, 1]
    extra = corp.points[eligible, 3] > count
    buckets = {
        'ordinary': (count > 1) & ~extra,
        'single': (count == 1) & ~extra,
        'face': extra,
        'exile': extra,
    }
    warmed = False
    results = {}
    for kind, mask in buckets.items():
        seen, timings, failures = set(), [], Counter()
        for f in rng.permutation(eligible[mask]):
            match = int(corp.games[corp.games_for_frame[f], 1])
            if match in seen:
                continue
            p = position_from_corpus(corp, f)
            if kind in ('face', 'exile') and not any(
                h.zone == (FACE if kind == 'face' else EXILE) for h in p.hidden
            ):
                continue
            if kind in ('ordinary', 'single') and (p.board[:, 0] == 2).any():
                continue
            try:
                _, exposed, _ = check_position(p, len(sampler.names))
                if not warmed:
                    sampler.sample(p, draws, np.random.default_rng(1))
                    warmed = True
                start = time.perf_counter()
                samples = sampler.sample(p, draws, rng)
                duration = time.perf_counter() - start
            except UnsupportedPosition as e:
                failures[str(e)] += 1
                continue
            if len(samples) != draws:
                raise AssertionError('Wrong number of worlds')
            for w in samples:
                expected = Counter(dict(w.deck.main))
                if w.list_id is not None and expected != Counter(
                    {int(c): int(n) for c, n in sampler.catalog.decks[w.list_id] if n}
                ):
                    raise AssertionError('Wrong catalogue ID')
                if sampler.generator is not None:
                    if w.deck.sideboard is None or sum(n for _, n in w.deck.sideboard) > 15:
                        raise AssertionError('Missing or invalid sideboard')
                    combined = expected + Counter(dict(w.deck.sideboard))
                    if any(n > sampler.generator.caps[c] for c, n in combined.items()):
                        raise AssertionError('Main and sideboard exceed copy limits')
                if (
                    len(w.hand) != p.events[-1, 5]
                    or len(w.library) != p.events[-1, 7]
                    or set(w.objects) != {o.key for o in p.hidden}
                    or Counter([*w.hand, *w.library, *exposed, *w.objects.values()]) != expected
                ):
                    raise AssertionError('World violates public facts')
            if not seen:
                path = directory / (kind + '.json')
                dump_public(p, path)
                reloaded = load_public(path)
                a, b = (sampler.sample(arg, 8, np.random.default_rng(849)) for arg in (p, reloaded))
                if a != b:
                    raise AssertionError('Input round trip changed sampling')
            seen.add(match)
            timings.append(duration * 1000)
            if len(seen) >= positions:
                break
        if not timings:
            raise ValueError('No examples for ' + kind)
        results[kind] = dict(
            positions=len(seen),
            draws=draws,
            worlds=len(seen) * draws,
            abstentions=dict(failures),
            median_ms=float(np.median(timings)),
            p90_ms=float(np.percentile(timings, 90)),
        )
        print(kind, results[kind], flush=True)
    save_json(directory / 'audit.json', dict(results=results, violations=0, limit=256))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--deck-checkpoint', type=Path)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--match-checkpoint', type=Path)
    p.add_argument('--first-game', type=Path, help='Public summary for the same opponent')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--audit', type=Path)
    mode.add_argument('--example', type=Path)
    p.add_argument('--draws', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    earlier = None
    if args.first_game:
        if not args.match_checkpoint or not args.example:
            p.error('--first-game needs --match-checkpoint and --example')
        from .deck_match import FirstGame

        prior = read_json(args.first_game)
        earlier = FirstGame(prior['size'], tuple(prior['opponent']), tuple(prior['ours']))
    if args.audit:
        from .train import configure

        configure(args.seed)
    sampler = BeliefSampler.load(
        args.pack,
        args.model / 'best.npz',
        args.catalog,
        deck_checkpoint=args.deck_checkpoint,
        calibration=args.calibration,
        match_checkpoint=args.match_checkpoint,
    )
    if args.audit:
        args.audit.mkdir(exist_ok=True, parents=True)
        audit(Corpus(args.pack, verify=False), sampler, args.audit, draws=args.draws)
    else:
        observation = load_public(args.example)
        for i, world in enumerate(
            sampler.sample(
                observation, args.draws, np.random.default_rng(args.seed), first_game=earlier
            )
        ):
            source = (
                f'catalogue list {world.list_id}' if world.list_id is not None else 'generated list'
            )
            if earlier is not None:
                source = 'postboard estimate'
            print(f'World {i + 1}, {source}')
            if args.deck_checkpoint:
                for zone, cards in world.deck.named(sampler.names).items():
                    print(' ', zone, sum(cards.values()))
                    for name, n in cards.items():
                        print('    ', n, name)
            print('  Hand', [sampler.names[c] for c in world.hand])
            print('  Hidden objects', {k: sampler.names[c] for k, c in world.objects.items()})
            print(
                '  Library',
                len(world.library),
                'cards. Top three',
                [sampler.names[c] for c in world.library[:3]],
            )


if __name__ == '__main__':
    main()
