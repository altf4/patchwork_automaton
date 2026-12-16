"""Evaluate later-game deck inference with and without game-one public evidence."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from .data import Corpus
from .deck_data import PublicData, sideboards
from .deck_eval import counts, HandCheck, References
from .deck_match_train import paired_games, previous
from .deck_metrics import measure, paired, summary
from .deck_network import load_deck_net
from .deck_partition import MatchModel
from .deck_posterior import first_probabilities, public_bins
from .deck_sampling import DeckGenerator
from .network import load_model
from .retrieval import Catalog
from .schema import S, digest, read_json, save_json
from .train import configure


def later_frames(c, data, split):
    """One eligible later-game public frame per match with a recorded first game."""
    prev, games = paired_games(c, split).T
    previous_ids = np.full(len(c.games), -1, np.int32)
    previous_ids[games] = prev
    records = c.games_for_frame
    frames = np.flatnonzero(previous_ids[records] >= 0)
    frames = frames[data.size[frames] > np.count_nonzero(data.public[frames], axis=1)]
    rng = np.random.default_rng(1719 + split)
    rng.shuffle(frames)
    _, first = np.unique(c.games[records[frames], 1], return_index=True)
    selected = frames[first]
    rng.shuffle(selected)
    return selected, previous_ids[records[selected]]


def independent(ref, mix, gen, z, visible, known, size, draws, rng):
    """Reproduce the single-game mixture on this exact subset of positions."""
    p = first_probabilities(gen, z, known, size)
    samples, ok = ref.sample(
        z, visible, size, draws, mix['limit'], rng, known, p, np.asarray(mix['coefficients'])
    )
    weights = np.asarray(mix['fractions'])[public_bins(known.sum(1))]
    direct = rng.random((len(z), draws)) < np.where(ok, weights, 1.0)[:, None]
    copies = np.repeat(z, draws, axis=0)
    main = gen.main(copies, np.repeat(known, draws, axis=0), np.repeat(size, draws), rng)
    shape = (len(z), draws, gen.n)
    result = np.where(direct[:, :, None], main.reshape(shape), samples['ranked'][0])
    side = gen.side(copies, result.reshape(-1, gen.n), rng)
    return result.astype(np.int16), side.reshape(shape).astype(np.int16)


def unseen_names(c, earlier, frames, n):
    """Exclude names shown by either player at any observed point in the two inputs.

    This scoring mask only. For game three the model saw games one and three.
    """
    unknown = np.ones((len(earlier), n), bool)
    for i, (g, f) in enumerate(zip(earlier, frames, strict=True)):
        for game, last in [(g, c.foffset[g] + c.games[g, 5] - 1), (c.games_for_frame[f], f)]:
            start = c.ooffset[c.foffset[game]]
            end = c.ooffset[last] + c.points[last, 2]
            unknown[i, c.objects[start:end, 0]] = False
            offset = c.eoffset[game]
            unknown[i, c.events[offset : offset + c.points[last, 0] + 1, S:]] = False
    return unknown


def evaluate(args):
    configure(42)
    started = time.monotonic()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    c = Corpus(args.pack, verify=False)
    data = PublicData(args.features, c)
    side, valid = sideboards(args.side, c)
    vocab = c.receipt['vocab_sha256']
    if data.info['encoder_sha256'] != digest(args.encoder):
        raise ValueError('Mismatched histories')
    enc = load_model(args.encoder, c.traits, vocab)
    hand = HandCheck(enc)
    cat = Catalog.load(args.catalog, vocab)
    ref = References(cat, enc, c, side, valid)
    mix = read_json(args.calibration)
    if (
        mix['checkpoint'] != digest(args.model)
        or mix['split'] != 1
        or mix['catalog'] != digest(args.catalog)
    ):
        raise ValueError('Incorrect validation mixture')
    gen = DeckGenerator(
        load_deck_net(args.model, c.traits, vocab, digest(args.encoder)), compiled=args.compiled
    )
    model = MatchModel.load(args.swaps, c.traits, vocab, gen)
    frames, previous_ids = later_frames(c, data, args.split)
    if args.matches:
        frames, previous_ids = frames[: args.matches], previous_ids[: args.matches]
    games = c.games_for_frame[frames]
    if (
        np.any(c.games[previous_ids, 0] != c.games[games, 0])
        or np.any(c.games[games, 3] <= 1)
        or np.any(c.games[previous_ids, 3] != 1)
        or len(np.unique(c.games[games, 1])) != len(games)
        or not valid[games].all()
    ):
        raise ValueError('Invalid match comparison')
    k, n = args.draws, len(frames)
    paths = {
        name: digest(getattr(args, name))
        for name in ('model', 'catalog', 'encoder', 'calibration', 'side')
    }
    protocol = dict(
        split=args.split,
        observations=n,
        draws=k,
        limit=args.limit,
        compiled=args.compiled,
        batch=args.batch,
        registration=digest(args.swaps / 'pairs.npz'),
        swaps=digest(args.swaps / 'best.npz'),
        features=digest(args.features / 'features.json'),
        **paths,
        source={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
    )
    save_json(out / 'protocol.json', protocol)
    print('Predicting', n, 'later-game positions', flush=True)
    rng = np.random.default_rng(8107 + args.split)
    generators = [np.random.default_rng(7561 + args.split) for _ in range(3)]
    land = c.traits[:, c.vocab['features'].index('type.land')] > 0
    meta = dict(
        frames=frames,
        game=c.games[games, 3],
        exposed=np.count_nonzero(data.public[frames], axis=1),
        previous=np.zeros(n, np.int32),
        fallback=np.zeros(n, bool),
    )
    combined_pool = {row.tobytes() for row in model.total.T}
    meta['novel_combined'] = np.zeros(n, bool)
    meta['unseen_copies'] = np.zeros(n, np.int32)
    records = {}
    for start in range(0, n, args.batch):
        sl = slice(start, start + args.batch)
        group, f = games[sl], frames[sl]
        earlier = [previous(c, data, g) for g in previous_ids[sl]]
        meta['previous'][sl] = [len(p.opponent) for p in earlier]
        v, z, size = data.public[f], data.context[f], data.size[f]
        known = counts(v, gen.n)
        estimates = {'independent': independent(ref, mix, gen, z, v, known, size, k, rng)}
        variants = (
            ('size_only', [replace(p, opponent=(), ours=()) for p in earlier]),
            ('their_cards', [replace(p, ours=()) for p in earlier]),
            ('both', earlier),
        )
        for (name, evidence), local in zip(variants, generators):
            x, y, used = model.draw(evidence, size, known, z, k, local, limit=args.limit)
            estimates[name] = x, y
            if name == 'both':
                meta['fallback'][sl] = used
                for i, past in enumerate(earlier):
                    before = np.bincount(past.opponent, minlength=gen.n)
                    if (
                        (x[i] + y[i] < before).any()
                        or ((x[i] + y[i]).sum(1) < past.size).any()
                        or ((x[i] + y[i]).sum(1) > past.size + 15).any()
                    ):
                        raise ValueError('Earlier evidence lost')
        # Decode the current answer only after completing predictions for every arm.
        deck = c.decks_dense[group]
        target = counts(deck[:, :, 0], gen.n, deck[:, :, 1])
        actual_side = counts(side[group], gen.n)
        has_hand = c.points[f, 1] > 0
        meta['novel_combined'][sl] = [
            row.tobytes() not in combined_pool for row in target + actual_side
        ]
        unseen = unseen_names(c, previous_ids[sl], f, gen.n)
        truth_size = (target * unseen).sum(1)
        meta['unseen_copies'][sl] = truth_size
        for name, (x, y) in estimates.items():
            metrics = measure(target, actual_side, known, x, y, land)
            metrics['combined_exact'] = (
                ((x + y) == (target + actual_side)[:, None, :]).all(2).mean(1)
            )
            novel_hit = (np.minimum(x, target[:, None, :]) * unseen[:, None, :]).sum(2)
            predicted = (x * unseen[:, None, :]).sum(2)
            metrics['unseen_recall'] = novel_hit.mean(1) / np.maximum(1, truth_size)
            metrics['unseen_f1'] = (
                2 * novel_hit / np.maximum(1, predicted + truth_size[:, None])
            ).mean(1)
            if has_hand.any():
                check = hand.measure(c, f[has_hand], z[has_hand], known[has_hand], x[has_hand])
                for key, vals in check.items():
                    metrics[key] = np.full(len(f), np.nan)
                    metrics[key][has_hand] = vals
            store = records.setdefault(name, {})
            for key, vals in metrics.items():
                if key not in store:
                    store[key] = np.full(n, np.nan)
                store[key][sl] = vals
        if start % (args.batch * 16) == 0:
            print(
                'Scored',
                start + len(f),
                'seconds',
                round(time.monotonic() - started, 1),
                flush=True,
            )

    novel = np.array([d.tobytes() not in ref.index for d in c.decks_dense[games]])
    masks = dict(
        all=np.ones(n, bool),
        novel=novel,
        novel_combined=meta['novel_combined'],
        known_combined=~meta['novel_combined'],
        game2=meta['game'] == 2,
        game3=meta['game'] == 3,
        fallback=meta['fallback'],
        supported=~meta['fallback'],
        current_empty=meta['exposed'] == 0,
        current_nonempty=meta['exposed'] > 0,
        nonempty_side=(side[games] != 0).any(1),
    )
    results = {}
    for label, mask in masks.items():
        if not mask.any():
            continue
        result = dict(positions=int(mask.sum()), methods={}, paired={})

        def section(key):
            if key.startswith(('first_hand', 'hand_')):
                return 'hand'
            return 'unseen' if key.startswith('unseen_') else 'deck'

        for subset, select in [
            ('deck', mask),
            ('hand', mask & (c.points[frames, 1] > 0)),
            ('unseen', mask & (meta['unseen_copies'] > 0)),
        ]:
            if not select.any():
                continue
            rows = {}
            for name, metrics in records.items():
                rows[name] = {
                    key: values for key, values in metrics.items() if section(key) == subset
                }
                if not all(np.isfinite(v[select]).all() for v in rows[name].values()):
                    raise ValueError('Nonfinite score')
                result['methods'].setdefault(name, {})[subset] = summary(rows[name], select)
            if select.sum() >= 2:
                for name in ('size_only', 'independent', 'their_cards'):
                    result['paired'].setdefault('both_' + name, {})[subset] = paired(
                        rows['both'], rows[name], select
                    )
        results[label] = result
    save_json(
        out / 'results.json',
        dict(protocol=protocol, slices=results, seconds=time.monotonic() - started),
    )
    np.savez_compressed(
        out / 'positions.npz',
        **meta,
        novel=novel,
        **{m + '_' + k: v for m, r in records.items() for k, v in r.items()},
    )
    for name, metrics in results['all']['methods'].items():
        print(
            name,
            {
                key: round(metrics['deck'][key], 5)
                for key in (
                    'unknown_overlap',
                    'top_unknown_overlap',
                    'count_score',
                    'top_exact',
                    'side_f1',
                )
            },
            'first_hand_hit',
            round(metrics['hand']['first_hand_hit'], 5),
            flush=True,
        )
    print('DONE', round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        'pack',
        'encoder',
        'catalog',
        'model',
        'side',
        'features',
        'calibration',
        'swaps',
        'out',
    ):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--limit', type=int, default=64)
    parser.add_argument('--draws', type=int, default=32)
    parser.add_argument('--matches', type=int, default=0)
    parser.add_argument('--split', type=int, choices=(1, 2), required=True)
    parser.add_argument('--compiled', action='store_true')
    evaluate(parser.parse_args())
