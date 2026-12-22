"""A portable public-only deck reader for a single player perspective."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from ..deck_match import FirstGame
from ..deck_sampling import DeckList
from ..sampler import Position, UnsupportedPosition, check_position
from ..schema import digest, read_json
from .conditioning import evidence, law, validate
from .posterior import BINS, Predictor, labels_for, top_names
from .public import bag, check_inventory, encode
from .templates import best
from .worlds import distribution, ranked, validate_selection


def template(bank, index):
    main = tuple((int(i), int(n)) for i, n in bank.cat.decks[index] if n)
    return DeckList(main, list_id=int(index))


def make_main(exposed, predictions, size):
    counts = Counter(exposed)
    counts.update(int(i) for i in predictions if i)
    if counts.total() != size:
        raise ValueError('Size changed')
    return DeckList(tuple(sorted(counts.items())))


@dataclass(frozen=True)
class Recognition:
    """Point decisions, threshold probabilities and an optional joint list sampler.

    Reports the current main only. The point estimate can differ from every
    registered deck. World samples are coherent training mains from a separately
    calibrated shortlist. They need not average to the point forecast.
    """

    consensus: DeckList
    closest: DeckList | None
    repaired: DeckList
    families: tuple[tuple[str, float], ...]
    _known: Counter = field(repr=False)
    _prob: np.ndarray = field(repr=False)
    _bank: object = field(repr=False)
    _distribution: tuple | None = field(repr=False)

    def at_least(self, card_id: int, copies: int = 1) -> float:
        """Probability that this many copies occur in the full main, including shown cards."""
        space = self._bank.space
        if (
            not isinstance(card_id, (int, np.integer))
            or not 4 <= card_id < len(space.caps)
            or not isinstance(copies, (int, np.integer))
            or copies < 1
        ):
            raise ValueError('Expected a card identity and a positive copy count')
        if self._known[card_id] >= copies:
            return 1.0
        if copies > space.caps[card_id]:
            return 0.0
        return float(self._prob[space.offset[card_id] + copies - 1])

    def sample(self, n: int, rng: np.random.Generator) -> list[DeckList]:
        """Sample one complete compatible main per imagined world."""
        if not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError('Supply a positive sample count')
        if self._distribution is None:
            raise UnsupportedPosition('No compatible main. Only point predictions are available.')
        ix, weights = self._distribution
        return [template(self._bank, j) for j in rng.choice(ix, size=n, p=weights)]


class DeckRecognizer:
    def __init__(self, names, predictor, calibration, worlds, conditioning=None):
        if (
            calibration['signature'] != predictor.signature
            or calibration['split'] != 1
            or calibration['smoke']
            or tuple(calibration['bins']) != BINS
        ):
            raise ValueError('Expected validation-only mixture weights')
        self.engine = predictor
        self.names = tuple(names)
        self.lookup = {n: i for i, n in enumerate(self.names)}
        self.calibration = calibration
        self.strength = validate_selection(worlds, predictor.signature)
        self.conditioning = (
            validate(conditioning, predictor.signature) if conditioning is not None else None
        )

    @classmethod
    def load(cls, root):
        root = Path(root)
        vocab = read_json(root / 'vocab.json')
        if digest(root / 'traits.npy') != vocab['traits_sha256']:
            raise ValueError('Wrong traits')
        net = Predictor.load(
            root / 'fit', root / 'lists', np.load(root / 'traits.npy'), digest(root / 'vocab.json')
        )
        return cls(
            vocab['names'],
            net,
            read_json(root / 'selection.json'),
            read_json(root / 'worlds.json'),
            read_json(root / 'conditioning.json')
            if (root / 'conditioning.json').is_file()
            else None,
        )

    def infer(
        self,
        position: Position,
        *,
        game: int = 1,
        queue: str | None = None,
        first: FirstGame | None = None,
        mode: str | None = None,
        sampling: str = 'counts',
    ) -> Recognition:
        """Use all events through a supported main-one or end-step boundary.

        Use a fresh prefix for each call. Set first only to previously observed
        game-one evidence in this match. Never submit the opponent's registered list.
        Explicit private information and legal restrictions require the full sampler.
        """
        if sampling not in ('counts', 'soft') or (sampling == 'soft' and self.conditioning is None):
            raise ValueError('Use counts or load the optional soft family calibration')
        n = len(self.names)
        size, exposed, reserve = check_position(position, n)
        if len(reserve) != len(exposed) or any(o.allowed is not None for o in position.hidden):
            raise UnsupportedPosition('The deck reader accepts public evidence only')
        if size > self.engine.bank.bound:
            raise UnsupportedPosition('Size exceeds trained support')
        check_inventory(exposed, size, n)
        x = encode(position, n, size, exposed, game=game, queue=queue, first=first)
        if mode is None:
            mode = 'match' if first is not None else ('event' if x['extra'][0, 2] else 'public')
        if (mode == 'public' and x['extra'][0, 2]) or (first is not None and mode != 'match'):
            raise ValueError('Evidence and mode disagree')
        shown = bag(exposed, max(1, len(exposed)))[None]
        q, neural, empirical, valid = self.engine.combine(x, shown, self.calibration, mode)
        bank = self.engine.bank
        point = top_names(bank.space, q.copies, np.array([size - len(exposed)]))[0]
        main = make_main(exposed, point, size)
        features = x['extra'][0]
        j, available, repaired = best(bank, features, shown[0], q.copies[0])
        if available != bool(valid[0]):
            raise ValueError('Compatibility changed')
        closest, worlds = None, None
        if available:
            closest = template(bank, j)
            if sampling == 'counts':
                proposals = ranked(bank, features, shown[0], neural.copies[0], empirical.copies[0])
                worlds = distribution(proposals, self.strength[mode])
            else:
                proposals = evidence(bank, features, shown[0], neural, empirical, 0)
                worlds = law(proposals, self.conditioning[mode]['soft'][labels_for(x)[0]])
        ordered = np.argsort(-q.family[0], kind='stable')
        families = tuple((bank.space.labels[i], float(q.family[0, i])) for i in ordered)
        return Recognition(
            main, closest, repaired, families, Counter(exposed), q.copies[0], bank, worlds
        )
