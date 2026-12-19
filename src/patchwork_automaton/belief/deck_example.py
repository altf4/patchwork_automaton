"""Anonymous validation trajectories for inspecting closed-decklist inference."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .data import Corpus
from .deck_data import sideboards
from .deck_sampling import representative
from .sampler import BeliefSampler, PublicMemory, check_position
from .schema import digest, save_json
from .worlds import position_from_corpus, dump_public


def scenarios(c, sampler, side):
    """First eligible games in validation order, without inspecting model predictions."""
    index = {d.tobytes() for d in sampler.catalog.decks}
    chosen = set()
    for g in c.splits[1]:
        if c.decks_dense[g, :, 1].sum() != 60 or np.count_nonzero(side[g]) != 15:
            continue
        novel = c.decks_dense[g].tobytes() not in index
        if novel in chosen:
            continue
        frames = c.foffset[g] + np.arange(c.games[g, 5])
        events = c.events[c.eoffset[g] + c.points[frames, 0]]
        snapshots = {}
        for f, e in zip(frames, events):
            if e[0] in (1, 3, 5, 7, 9) and e[1] == 11 and c.points[f, 1] == c.points[f, 3]:
                p = position_from_corpus(c, f)
                if not (p.board[:, 0] == 2).any():
                    snapshots[int(e[0])] = p
        if len(snapshots) != 5:
            continue
        if len(check_position(snapshots[9], len(c.names))[1]) < 6:
            continue
        yield g, novel, snapshots
        chosen.add(novel)
        if len(chosen) == 2:
            return
    raise ValueError('Missing trajectory')


def export(args):
    c = Corpus(args.pack, verify=False)
    side, valid = sideboards(args.side, c)
    belief = BeliefSampler.load(
        args.pack,
        args.encoder,
        args.catalog,
        deck_checkpoint=args.model,
        calibration=args.calibration,
    )
    args.out.mkdir(exist_ok=False, parents=True)
    cases = []
    for g, novel, observations in scenarios(c, belief, side):
        memory = PublicMemory(belief)
        steps = []
        for turn, pos in sorted(observations.items()):
            _, seen, _ = check_position(pos, len(c.names))
            rng = np.random.default_rng(1425 + int(novel) * 100 + turn)
            draws = belief.sample_decks(pos, 128, rng, memory=memory)
            center = representative(draws)
            assert center in draws
            if turn == 5:
                dump_public(pos, args.out / ('novel.json' if novel else 'familiar.json'))
            candidates = [center, *draws[:4]]
            record = dict(
                turn=turn,
                seen=dict(Counter(c.names[i] for i in seen)),
                predictions=[row.named(c.names) for row in candidates],
            )
            for part in ('main', 'sideboard'):
                # Per-identity frequencies over all 128 samples, including repeated lists.
                hits = Counter(i for d in draws for i, n in getattr(d, part) if n)
                record[part] = {c.names[i]: n for i, n in hits.items()}
            record['generated'] = sum(d.list_id is None for d in draws)
            steps.append(record)
        assert valid[g]
        answer = {
            'main': {c.names[i]: int(n) for i, n in c.decks_dense[g] if n},
            'sideboard': dict(Counter(c.names[i] for i in side[g] if i)),
        }
        cases.append(dict(novel=bool(novel), actual=answer, steps=steps))
    cases.sort(key=lambda obj: obj['novel'])
    save_json(
        args.out / 'examples.json',
        dict(
            samples=128,
            split='validation',
            cases=cases,
            model=digest(args.model),
            calibration=digest(args.calibration),
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('pack', 'side', 'model', 'encoder', 'catalog', 'calibration', 'out'):
        p.add_argument('--' + field, type=Path, required=True)
    export(p.parse_args())
