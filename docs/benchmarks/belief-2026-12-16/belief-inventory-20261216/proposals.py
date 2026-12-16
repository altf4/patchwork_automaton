"""Score compatible inventories. Only public inputs enter the two list samplers."""
from dataclasses import dataclass
import numpy as np

from patchwork_automaton.belief.recognition.hands import select_lists
from patchwork_automaton.belief.recognition.templates import quantiles
from patchwork_automaton.belief.recognition.worlds import LIMIT
from patchwork_automaton.belief.retrieval import softmax

PUBLIC = ('current', 'score_first', 'direct')
MAIN = ('current', 'score_first', 'nearest_short', 'nearest_all', 'true')
ARMS = MAIN + ('direct',)


@dataclass
class Forecast:
    ids: np.ndarray  # Catalogue indices for all compatible complete lists.
    # In each law, the first array indexes ids, the second holds probabilities.
    laws: dict
    draws: dict
    size: int
    seen: int


def forecast(bank, extra, shown, correction, delta, odds, coins, limit=LIMIT):
    """No actual deck, family label or hand is passed to this function."""
    size, game, queue = map(int, extra)
    exposed = shown[shown > 0].tolist()
    ids, p = bank.posterior(size, exposed, game, queue)
    if not len(ids) or not np.all(p > 0):
        raise ValueError('Expected supported panel and positive compatible weights')
    # All cards have copy thresholds, e.g. Bolt x3 contributes 1, 2 and 3.
    # Float64 accumulation and clipped tag odds reproduce the frozen code exactly.
    tags = bank.tags[ids]
    family = np.where(tags >= 0, odds[tags], 0.)
    copies = delta[bank.slot[ids, :size]].sum(1, dtype=float)
    adjustments = correction @ np.stack((copies, family))
    full = softmax(np.log(p) + adjustments)
    position = np.arange(len(ids), dtype=np.int32)
    before, prior = quantiles(position, p, limit)
    current = softmax(np.log(prior) + adjustments[before])
    after, revised = quantiles(position, full, limit)
    laws = dict(current=(before, current), score_first=(after, revised), direct=(position, full))
    draws = {k: select_lists(ids[j], w, coins) for k, (j, w) in laws.items()}
    return Forecast(ids, laws, draws, size, len(exposed))


def closest(subset, missing, probability):
    """Maximize copy overlap, then the same public probability, then stable order."""
    distance = missing[subset]
    best = subset[distance == distance.min()]
    return best[np.argmax(probability[best])], len(best)


def diagnose(bank, pred, target, true_family):
    """Privileged checks on completed public decisions. No hand contents are used."""
    ids, laws = pred.ids, pred.laws
    n_visible = pred.seen
    left = pred.size - n_visible
    slots = bank.slot[ids, :pred.size]
    # An unrepresented true threshold cannot match any inventory. Do not drop
    # such copies from the denominator (or let padding index the last element).
    y = np.zeros(bank.space.width, bool)
    y[target[target >= 0]] = True
    missing = pred.size - y[slots].sum(1, dtype=np.int32)
    if missing.min() < 0 or missing.max() > left or left < 1:
        raise ValueError('Compatibility or duplicate count error')
    full = laws['direct'][1]
    tags = bank.tags[ids]
    same = (tags == true_family) if true_family >= 0 else None
    audit = dict(compatible=len(ids), exposed=n_visible, remaining=left, main_size=pred.size,
                 compressed=int(len(ids) > LIMIT), family_label=int(same is not None))
    choices, metrics = {}, {}
    for name, (subset, weight) in laws.items():
        which, ties = closest(subset, missing, full)
        loss = missing[subset]
        # These inventory scores are expectations over the complete sampling
        # distribution, so they are independent of the particular 64 draws.
        metrics[name] = dict(
            inventory=1. - (loss @ weight) / left,
            miss=loss @ weight,
            exact_list=weight[loss == 0].sum(),
            within4=weight[loss <= 4].sum(),
            tag_mass=weight[same[subset]].sum() if same is not None else np.nan,
        )
        audit.update({
            name + '_candidates': len(subset),
            name + '_min_miss': missing[which],
            name + '_ties': ties,
            name + '_kept_mass': full[subset].sum(),
            name + '_best_mass': weight[loss == missing[which]].sum(),
            name + '_family_present': int(same[subset].any()) if same is not None else np.nan,
        })
        if name in ('current', 'direct'):
            label = 'nearest_short' if name == 'current' else 'nearest_all'
            choices[label] = int(ids[which])
            metrics[label] = dict(
                inventory=1. - missing[which] / left, miss=missing[which],
                exact_list=float(missing[which] == 0), within4=float(missing[which] <= 4),
                tag_mass=float(same[which]) if same is not None else np.nan,
            )
    metrics['true'] = dict(inventory=1., miss=0., exact_list=1., within4=1., tag_mass=np.nan)
    assert audit['direct_min_miss'] <= min(audit['current_min_miss'], audit['score_first_min_miss'])
    return choices, audit, metrics
