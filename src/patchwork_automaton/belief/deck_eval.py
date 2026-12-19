"""Closed-list validation and matched comparison of complete sampled registrations."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus, expand
from .deck_data import PublicData, sideboards
from .deck_metrics import measure, paired, summary, similarity
from .deck_network import load_deck_net
from .deck_sampling import DeckGenerator
from .deck_posterior import factors, first_probabilities, public_bins
from .network import load_model, log_masked
from .retrieval import Catalog, softmax
from .schema import digest, save_json, read_json
from .train import configure


def one_per_match(c, public, split, limit=0):
    """Uniform frame per match selected using only public quantities and partition IDs."""
    game = c.games_for_frame
    frames = np.flatnonzero(c.games[game, 2] == split)
    frames = frames[public.size[frames] > np.count_nonzero(public.public[frames], axis=1)]
    rng = np.random.default_rng(4821 + split)
    rng.shuffle(frames)
    _, first = np.unique(c.games[game[frames], 1], return_index=True)
    frames = frames[first]
    rng.shuffle(frames)
    return frames[:limit] if limit else frames


def counts(ids, n, qty=None):
    result = np.zeros((len(ids), n), np.int16)
    np.add.at(result, (np.arange(len(ids))[:, None], ids), 1 if qty is None else qty)
    result[:, 0] = 0
    return result


class HandCheck:
    """Apply the frozen hand decoder to each proposed main deck before scoring its output."""

    def __init__(self, encoder):
        self.model = encoder
        self.cards = encoder.cards()

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, 192], tf.float32),
            tf.TensorSpec([None, None], tf.int32),
            tf.TensorSpec([None, None], tf.float32),
            tf.TensorSpec([None, None], tf.float32),
        ]
    )
    def first(self, z, ids, count, remaining):
        keys = self.model.list_embeddings(self.cards, ids, count)
        features = self.model.features(self.cards, z, keys, ids)
        logits = self.model.first(features) + log_masked(remaining)
        return tf.nn.softmax(logits)

    def measure(self, c, frames, z, visible, draws):
        n, k, v = draws.shape
        main = draws.reshape(n * k, v)
        row, card = np.nonzero(main)
        length = np.bincount(row, minlength=n * k)
        _, col = expand(length)
        ids = np.zeros((n * k, int(length.max())), np.int32)
        ids[row, col] = card
        copies = np.zeros_like(ids, np.float32)
        copies[row, col] = main[row, card]
        pool = copies - visible[np.arange(n * k)[:, None] // k, ids]
        probs = self.first(np.repeat(z, k, axis=0), ids, copies, pool).numpy()
        # Read only the answers for this position after the prediction.
        hand_size = c.points[frames, 1]
        target = np.zeros((n, v), np.int16)
        rr, j = expand(hand_size)
        labels = c.slots[c.qoffset[frames][rr] + j, 0]
        np.add.at(target, (rr, labels), 1)
        hits = (target[row // k, card] > 0) * probs[row, col]
        prob = np.bincount(row // k, weights=hits, minlength=n) / k
        possible = (draws >= (target + visible)[:, None, :]).all(axis=2)
        return {
            'first_hand_hit': prob,
            'hand_possible_in_draw': possible.mean(1),
            'hand_possible_in_set': possible.any(1).astype(float),
        }


class References:
    """The old closed-list neural ranker and exposure-weighted prior share proposals."""

    def __init__(self, cat, model, c, side, valid):
        self.cat = cat
        self.model = model
        self.keys = model.list_embeddings(
            model.cards(),
            tf.constant(cat.decks[:, :, 0], tf.int32),
            tf.constant(cat.decks[:, :, 1], tf.float32),
        ).numpy()
        self.index = {d.tobytes(): i for i, d in enumerate(cat.decks)}
        # Each train-only registration is equally likely given an identical main deck.
        # This extends the main-only baselines for a separate sideboard comparison.
        ids = np.array([self.index[d.tobytes()] for d in c.decks_dense[c.splits[0]]])
        sort = np.argsort(ids, kind='stable')
        start = np.cumsum(cat.frequency) - cat.frequency
        if not valid[c.splits[0]].all() or not np.array_equal(np.bincount(ids), cat.frequency):
            raise ValueError('Wrong reference registrations')
        self.start = start
        self.sides = side[c.splits[0][sort]]

    def sample(self, z, visible, size, k, limit, rng, known, prob, coefficients):
        cat = self.cat
        q = tf.math.l2_normalize(
            self.model.list_query(tf.constant(z)), axis=1, epsilon=1.0e-6
        ).numpy()
        chosen = np.zeros((3, len(size), k), np.int32)
        support = np.zeros(len(size), bool)
        for i, total in enumerate(size):
            ix, log, weighted = cat.subset(
                int(total), tuple(sorted(int(v) for v in visible[i] if v)), limit, rng
            )
            if not len(ix):
                continue
            support[i] = True
            old = 20.0 * (self.keys[ix] @ q[i])
            w = coefficients[public_bins(known[i].sum())]
            ranked = log + factors(cat.decks[ix], known[i], log, weighted, old, prob[i]) @ w
            for array, weights in zip(chosen, (weighted, log + old, ranked)):
                array[i] = rng.choice(ix, size=k, p=softmax(weights))
        result = {}
        for name, idx in zip(('prior', 'old', 'ranked'), chosen):
            main = cat.copies[:, idx].transpose(1, 2, 0).astype(np.int16, order='C')
            sel = self.start[idx] + rng.integers(cat.frequency[idx])
            side = counts(self.sides[sel].reshape(len(size) * k, -1), cat.ncards).reshape(
                main.shape
            )
            result[name] = (main, side)
        return result, support


def fit_mix(frame_info, reports, dist):
    """Fit the fraction of independent neural completions under a proper copy-count score."""
    groups = public_bins(frame_info['exposed'])
    support = frame_info['supported']
    fractions = []
    for j in range(5):
        m = (groups == j) & support
        if m.sum() < 64:
            m = support
        diff = reports['ranked']['count_score'][m] - reports['neural']['count_score'][m]
        avg = dist[m].mean()
        optimum = (diff.mean() + avg) / (2 * avg) if avg > 0 else 0.0
        fractions.append(round(float(np.clip(optimum, 0, 1)), 3))
    return fractions


def evaluate(args):
    configure(42)
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    c = Corpus(args.pack, verify=False)
    public = PublicData(args.features, c)
    side, valid = sideboards(args.side, c)
    identity = c.receipt['vocab_sha256']
    enc_hash = digest(args.encoder)
    if enc_hash != public.info['encoder_sha256']:
        raise ValueError('Mismatched encoder')
    cat = Catalog.load(args.catalog, identity)
    encoder = load_model(args.encoder, c.traits, identity)
    ref = References(cat, encoder, c, side, valid)
    checkpoint = digest(args.model)
    net = load_deck_net(args.model, c.traits, identity, enc_hash)
    gen = DeckGenerator(net, compiled=args.compiled)
    if args.split == 2 and not args.calibration:
        raise ValueError('Lock validation mixture before evaluating the test set')
    rank = read_json(args.ranking)
    if (
        rank['checkpoint'] != checkpoint
        or rank['catalog'] != digest(args.catalog)
        or rank['split'] != 1
        or rank['limit'] != args.limit
    ):
        raise ValueError('Mismatched ranking parameters')
    coefficients = np.array(rank['coefficients'])
    mixture = None
    if args.calibration:
        mix = read_json(args.calibration)
        if (
            mix['checkpoint'] != checkpoint
            or mix['catalog'] != digest(args.catalog)
            or mix['split'] != 1
            or mix['limit'] != args.limit
            or mix['ranking'] != digest(args.ranking)
        ):
            raise ValueError('Invalid mixture calibration')
        mixture = np.asarray(mix['fractions'])
    frames = one_per_match(c, public, args.split, args.matches)
    games = c.games_for_frame[frames]
    if len(set(c.games[games, 1])) != len(frames) or not valid[games].all():
        raise ValueError('Expected one labelled game per match')
    fmeta = dict(
        frames=frames,
        size=public.size[frames],
        exposed=np.count_nonzero(public.public[frames], axis=1),
        turn=c.events[c.eoffset[games] + c.points[frames, 0], 0],
        game=c.games[games, 3],
        supported=np.zeros(len(frames), bool),
    )
    protocol = dict(
        split=args.split,
        positions=len(frames),
        draws=args.draws,
        limit=args.limit,
        compiled=args.compiled,
        encoder=enc_hash,
        checkpoint=checkpoint,
        catalog=digest(args.catalog),
        features=digest(args.features / 'features.json'),
        side=digest(args.side),
        source={p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        ranking=digest(args.ranking),
        fractions=mixture.tolist() if mixture is not None else None,
    )
    save_json(args.out / 'protocol.json', protocol)
    seed = np.random.SeedSequence(48190 + args.split)
    a, b, mrng = map(np.random.default_rng, seed.spawn(3))
    k, n = args.draws, len(c.names)
    land = c.traits[:, c.vocab['features'].index('type.land')] > 0
    hand_check = HandCheck(encoder)
    hand_records = {}
    records = {}
    distances = []
    print('scoring', len(frames), 'matches', k, 'draws each', flush=True)
    for i in range(0, len(frames), args.batch):
        sl = slice(i, i + args.batch)
        f = frames[sl]
        g = games[sl]
        v = public.public[f]
        z = public.context[f]
        size = public.size[f]
        known = counts(v, n)
        copies = np.repeat(z, k, axis=0)
        # All models produce their lists without the registered hand or deck.
        p = first_probabilities(gen, z, known, size)
        samples, ok = ref.sample(z, v, size, k, args.limit, a, known, p, coefficients)
        fmeta['supported'][sl] = ok
        main = gen.main(copies, np.repeat(known, k, axis=0), np.repeat(size, k), b)
        extra = gen.side(copies, main, b)
        shape = (len(f), k, n)
        samples['neural'] = (
            main.astype(np.int16).reshape(shape),
            extra.astype(np.int16).reshape(shape),
        )
        if mixture is not None:
            fraction = np.where(ok, mixture[public_bins(fmeta['exposed'][sl])], 1.0)
            use = mrng.random((len(f), k)) < fraction[:, None]
            combined = np.where(use[:, :, None], samples['neural'][0], samples['ranked'][0])
            board = gen.side(copies, combined.reshape(-1, n), mrng)
            samples['blend'] = (combined, board.astype(np.int16).reshape(shape))
        # Registration labels enter here, after predictions are finalized.
        deck = c.decks_dense[g]
        target = counts(deck[:, :, 0], n, deck[:, :, 1])
        registered = counts(side[g], n)
        for name, (x, y) in samples.items():
            mask = ok if name in ('prior', 'old', 'ranked') else np.ones(len(f), bool)
            if name not in records:
                records[name] = {}
            if mask.any():
                scored = measure(
                    target[mask], registered[mask], known[mask], x[mask], y[mask], land
                )
                if mixture is not None and name in ('old', 'blend', 'neural'):
                    hmask = mask & (c.points[f, 1] > 0)
                    if hmask.any():
                        hr = hand_check.measure(c, f[hmask], z[hmask], known[hmask], x[hmask])
                        destination = hand_records.setdefault(name, {})
                        for metric, value in hr.items():
                            if metric not in destination:
                                destination[metric] = np.full(len(frames), np.nan)
                            destination[metric][sl][hmask] = value
                for key, values in scored.items():
                    if key not in records[name]:
                        records[name][key] = np.full(len(frames), np.nan)
                    records[name][key][sl][mask] = values
        if mixture is None:
            # E||p-q||² over count thresholds. Independent draws correct for sample noise.
            x, y = samples['ranked'][0], samples['neural'][0]
            within = similarity(x).mean(1) + similarity(y).mean(1)
            together = similarity(np.concatenate([x, y], axis=1)).mean(1)
            cross = (2 * (2 * k - 1) * together - (k - 1) * within) / (2 * k)
            distances.append((within - 2 * cross) / (size - known.sum(1)))
        if i == 0 or (i // args.batch + 1) % 64 == 0:
            print(
                'matches', i + len(f), 'seconds', round(time.monotonic() - started, 1), flush=True
            )
    fmeta['novel'] = np.array([d.tobytes() not in ref.index for d in c.decks_dense[games]])
    fmeta['nonempty_side'] = (side[games] != 0).any(1)
    if mixture is None:
        fractions = fit_mix(fmeta, records, np.concatenate(distances))
        save_json(
            args.out / 'mixture.json',
            dict(
                split=args.split,
                checkpoint=checkpoint,
                catalog=digest(args.catalog),
                limit=args.limit,
                fractions=fractions,
                ranking=digest(args.ranking),
                coefficients=rank['coefficients'],
            ),
        )
        print('calibrated fractions', fractions, flush=True)
    ok = fmeta['supported']
    novel = fmeta['novel']
    counts_seen = fmeta['exposed']
    t = fmeta['turn']
    masks = dict(
        all=np.ones(len(frames), bool),
        matched=ok,
        unsupported=~ok,
        known_list=~novel,
        new_list=novel,
        new_matched=novel & ok,
        early=t <= 3,
        mid=(t >= 4) & (t <= 6),
        late=t >= 7,
        game1=fmeta['game'] == 1,
        postboard=fmeta['game'] > 1,
        nonempty_side=fmeta['nonempty_side'],
        side_matched=fmeta['nonempty_side'] & ok,
        empty_side=~fmeta['nonempty_side'],
        larger=fmeta['size'] > 60,
        **{f'visible_{i}': public_bins(counts_seen) == i for i in range(5)},
    )
    results = {}
    for label, mask in masks.items():
        if not mask.any():
            continue
        group = dict(
            positions=int(mask.sum()), supported=int((ok & mask).sum()), methods={}, paired={}
        )
        for name, rows in records.items():
            selected = mask & (ok if name in ('prior', 'old', 'ranked') else True)
            if selected.any():
                if any(not np.isfinite(a[selected]).all() for a in rows.values()):
                    raise ValueError('Missing predictions')
                group['methods'][name] = summary(rows, selected)
            if name in ('neural', 'blend', 'ranked') and (mask & ok).sum() >= 2:
                for baseline in ('prior', 'old'):
                    group['paired'][name + '_' + baseline] = paired(
                        rows, records[baseline], mask & ok
                    )
        results[label] = group
    if hand_records:
        selected = ok & (c.points[frames, 1] > 0)
        for group, mask in [
            ('hands_matched', selected),
            ('one_card_matched', selected & (c.points[frames, 1] == 1)),
        ]:
            if mask.sum() < 2:
                continue
            result = {name: summary(rows, mask) for name, rows in hand_records.items()}
            pairs = {
                name + '_old': paired(rows, hand_records['old'], mask)
                for name, rows in hand_records.items()
                if name != 'old'
            }
            results[group] = dict(positions=int(mask.sum()), methods=result, paired=pairs)
        for name, h in hand_records.items():
            records[name].update(h)
    np.savez_compressed(
        args.out / 'positions.npz',
        **fmeta,
        **{m + '_' + k: v for m, r in records.items() for k, v in r.items()},
    )
    save_json(
        args.out / 'results.json',
        dict(protocol=protocol, slices=results, seconds=time.monotonic() - started),
    )
    for name, s in results['matched']['methods'].items():
        print(
            name,
            'unknown overlap',
            round(s['unknown_overlap'], 4),
            'count score',
            round(s['count_score'], 4),
            'full exact',
            round(s['exact'], 4),
        )
    print('DONE seconds', round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('pack', 'features', 'side', 'model', 'encoder', 'catalog', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--ranking', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--split', type=int, choices=[1, 2], default=1)
    parser.add_argument('--limit', type=int, default=256)
    parser.add_argument('--draws', type=int, default=32)
    parser.add_argument('--matches', type=int, default=0)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--compiled', action='store_true')
    evaluate(parser.parse_args())
