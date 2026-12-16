"""Rebuild the scientific figures using only aggregate scores."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / 'figures'
OUT.mkdir(exist_ok=True)
INK = '#172e3f'
GRAY = '#516576'
TEAL = '#087967'
RUST = '#b34d1e'
BLUE = '#245db2'
VIOLET = '#7444a0'
GRID = '#dce4ec'
plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'figure.facecolor': 'white',
        'text.color': INK,
        'axes.labelcolor': GRAY,
        'xtick.color': GRAY,
        'ytick.color': GRAY,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.edgecolor': GRID,
        'axes.titleweight': 'bold',
        'font.size': 11,
        'axes.titlelocation': 'left',
        'axes.titlepad': 16,
        'axes.titlesize': 13,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'xtick.major.pad': 7,
        'ytick.major.pad': 6,
        'axes.axisbelow': True,
        'lines.linewidth': 2.4,
        'lines.markersize': 6.2,
        'legend.frameon': True,
        'legend.framealpha': 1.0,
        'legend.edgecolor': 'none',
        'legend.fontsize': 10.5,
    }
)


def rows(name):
    with (BASE / name).open() as file:
        return list(csv.DictReader(file))


def get(path):
    return json.loads((BASE / path).read_text())


full = (BASE / 'tables/curves.csv').exists()
directory = 'tables' if full else 'test-tables'
curves = {
    (r['panel'], r['context'], r['arm'], r['axis'], r['level']): r
    for r in rows(directory + '/curves.csv')
}
hand = {
    (r['context'], r['arm'], r['turn']): r
    for folder in ['transfer', 'exploratory']
    for r in rows(folder + '/scores.csv')
}


def frame(title, sub, foot, columns=2, width=12.8, height=5.7, left=0.071):
    fig, axes = plt.subplots(1, columns, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=left, right=0.965, top=0.705, bottom=0.205, wspace=0.23)
    fig.text(0.047, 0.925, title, weight=700, fontsize=18)
    fig.text(0.047, 0.857, sub, fontsize=11.5, color=GRAY)
    fig.text(0.047, 0.045, foot, fontsize=9.5, color=GRAY)
    return fig, axes[0]


def grid(ax, lo=0, hi=100, ticks=None):
    ax.grid(axis='y', color=GRID, lw=0.9)
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks if ticks is not None else np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def export(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=150, facecolor='white')
    plt.close(fig)
    print('wrote', name, flush=True)


def curve(ax, context, arm, field, label, color, style, *, panel='test', n=7, axis='turn'):
    levels = (
        [str(i) for i in range(1, n + 1)]
        if axis == 'turn'
        else ['0', '1', '2', '3-5', '6-9', '10+']
    )
    x = np.arange(1, len(levels) + 1)
    score = np.array([100 * float(curves[panel, context, arm, axis, i][field]) for i in levels])
    ax.plot(x, score, style, c=color, label=label, clip_on=False)
    ax.set_xlim(0.62, len(x) + 0.34)
    ax.set_xticks(x, levels)
    ax.set_xlabel(
        'Opponent’s completed turn' if axis == 'turn' else 'Copies currently visible', labelpad=10
    )
    return score


def points(ax, x, y, color, off):
    ax.annotate(
        f'{y:.1f}%',
        (x, y),
        xytext=(0, off),
        textcoords='offset points',
        ha='center',
        va='center',
        color=color,
        weight=650,
        fontsize=10,
    )


def progress():
    fig, (a, b) = frame(
        'How much of the opposing main deck can we infer?',
        'Game one  ·  One guess after each opposing end step  ·  All eligible lists, including those missing from the training catalogue',
        'Currently visible copies are excluded. Exact means every card name and quantity matches. Each turn includes only games that reached that boundary.',
    )
    for ax in (a, b):
        grid(ax, 0, 107)
    a.set_title('Unconfirmed copies recovered')
    v = curve(a, 'first_all', 'event', 'recovered', 'All lists', TEAL, 'o-')
    u = curve(
        a, 'new_list_all', 'event', 'recovered', 'Exact list absent from training', RUST, 's--'
    )
    for x in (1, 3, 5):
        points(a, x, v[x - 1], TEAL, 15)
        points(a, x, u[x - 1], RUST, -16)
    a.legend(loc='lower right', borderaxespad=0.85)
    b.set_title('How close was the whole list?')
    v = curve(b, 'first_all', 'event', 'within_three', 'At most 3 copies wrong', BLUE, '^--')
    u = curve(b, 'first_all', 'event', 'exact', 'Exact main', VIOLET, 'o-')
    b.legend(loc='upper left')
    for x in (1, 3, 5, 7):
        points(b, x, u[x - 1], VIOLET, -12 if x == 1 else -14)
    points(b, 5, v[4], BLUE, 12)
    export(fig, 'deck-progress')


def hand_gap():
    fig, (a, b) = frame(
        'The value of knowing the opposing deck',
        'Average share of the hand recovered  ·  12,000 distinct matches  ·  Same history decoder and 64 samples per position',
        'Game turns count both players. Supplied family uses an automatic label from the full list. Predicted family uses only public evidence.',
    )
    a.set_title('Hand recovery by game turn')
    labels = ['1–3', '4–6', '7+']
    arms = ['history', 'soft_match', 'given_family', 'given_history']
    title = ['Original, closed list', 'Predicted family', 'Supplied family', 'Supplied main']
    colors = [GRAY, BLUE, RUST, TEAL]
    x = np.arange(3)
    for i, arm in enumerate(arms):
        y = np.array([float(hand['all', arm, t]['matched']) * 100 for t in ('1-3', '4-6', '7+')])
        a.bar(x + (i - 1.5) * 0.19, y, width=0.164, color=colors[i], label=title[i])
    a.set_xticks(
        x,
        [
            f'{v}    (n = {int(hand["all", "history", k]["n"]):,})'
            for v, k in zip(labels, ('1-3', '4-6', '7+'))
        ],
        fontsize=9.5,
    )
    grid(a, 0, 46, [0, 10, 20, 30])
    a.legend(loc='upper center', ncol=2, columnspacing=1.3, handlelength=1.4, fontsize=9.6)
    a.set_xlabel('Game turns', labelpad=10)
    b.set_title('Share of the full-list advantage')
    tags = ['ever_none', 'ever_lands', 'ever_nonland']
    weights = np.array([float(hand[t, 'history', 'all']['share']) * 100 for t in tags])
    rect = b.bar(np.arange(3), weights, width=0.58, color=[BLUE, BLUE, GRAY])
    b.bar_label(rect, labels=[f'{w:.1f}%' for w in weights], padding=5, weight=650)
    grid(b, 0, 51, [0, 10, 20, 30, 40, 50])
    b.set_xticks([0, 1, 2], ['No card seen', 'Lands only', 'Any nonland'])
    b.set_xlabel('Opponent cards observed so far this game', labelpad=10)
    export(fig, 'hand-gap')


def memory():
    fig, (a, b) = frame(
        'What earlier games add to a deck prediction',
        'Later games with public evidence from game one  ·  Same positions and event type on both curves',
        'Left panel uses compatible opposing end steps. Right panel uses 1,307 ordinary-hand positions, holding the soft family sampler and its calibration fixed.',
    )
    a.set_title('Unconfirmed main-deck copies recovered')
    grid(a, 45, 96, [50, 60, 70, 80, 90])
    v = curve(a, 'with_game1', 'match', 'recovered', 'With game-one observations', TEAL, 'o-')
    w = curve(a, 'with_game1', 'event', 'recovered', 'Current game only', GRAY, 's--')
    points(a, 1, v[0], TEAL, 13)
    points(a, 1, w[0], GRAY, -14)
    a.legend(loc='lower right')
    b.set_title('Hand recovery by game turn')
    grid(b, 0, 33, [0, 5, 10, 15, 20, 25, 30])
    for i, (arm, label, color) in enumerate(
        [
            ('soft_erase', 'Current game only', GRAY),
            ('soft_match', 'With game-one observations', TEAL),
        ]
    ):
        x = [float(hand['with_game1', arm, k]['matched']) * 100 for k in ('1-3', '4-6', '7+')]
        rect = b.bar(np.arange(3) + (i - 0.5) * 0.36, x, width=0.31, color=color, label=label)
        b.bar_label(rect, labels=[f'{w:.1f}%' for w in x], padding=5, fontsize=10, weight=600)
    b.legend(loc='upper center', ncol=2, fontsize=9.5, handlelength=1.2)
    b.set_xticks([0, 1, 2], ['1–3', '4–6', '7+'])
    b.set_xlabel('Game turns, counting both players', labelpad=10)
    export(fig, 'match-memory')


def calendar():
    fig, (a, b) = frame(
        'What changes when we refresh the deck catalogue?',
        'Same December game-one positions  ·  Same pre-December network  ·  8,028 public observations across all turns',
        'Prior days exclude the test date. Recent lists get a 14-day half-life. Hindsight uses the full training fold, including later dates, as a reference.',
    )
    cal = {(r['model'], r['turn']): r for r in rows('asof/scores.csv') if r['context'] == 'first'}
    x = np.arange(1, 7)
    for ax, field, title in [
        (a, 'recovered', 'Unconfirmed copies recovered'),
        (b, 'exact', 'All copies correct'),
    ]:
        ax.set_title(title)
        if ax is a:
            grid(ax, 0, 103)
        else:
            grid(ax, 0, 70, [0, 10, 20, 30, 40, 50, 60, 70])
        for key, label, color, style in [
            ('mixed_lists', 'Full catalogue with hindsight', VIOLET, '^:'),
            ('recent', 'Prior days, weighted by recency', TEAL, 'o-'),
            ('frozen', 'Frozen on November 30', GRAY, 's--'),
        ]:
            y = [100 * float(cal[key, str(k)][field]) for k in x]
            ax.plot(x, y, style, color=color, label=label)
            ax.text(
                6.13, y[-1], f'{y[-1]:.1f}%', va='center', fontsize=10.2, color=color, weight=650
            )
        ax.set_xlim(0.8, 6.88)
        ax.set_xticks(x)
        ax.set_xlabel('Opponent’s completed turn', labelpad=10)
    a.legend(loc='lower right')
    export(fig, 'time-split')


def train():
    fig, (a, b) = frame(
        'Validation performance over 16 training epochs',
        'Dedicated network before combining with compatible lists  ·  Seed 42  ·  Each training window has a held-out validation set',
        'Dots mark selected epochs. The earlier fits share a validation set. The count-only control has no family target.',
    )
    a.set_title('Copy Brier score  ·  lower is better')
    b.set_title('Family accuracy  ·  higher is better')
    for folder, color, label, style in [
        ('fit', TEAL, 'Ordinary fit', '-'),
        ('earlier', VIOLET, 'Earlier matches only', '--'),
        ('strict', RUST, 'Earlier, no family target', ':'),
    ]:
        log = get(folder + '/epochs.json')
        choice = get(folder + '/result.json')['epoch']
        for ax, name, scale in [(a, 'count_brier', 1), (b, 'family_hit', 100)]:
            if folder == 'strict' and name == 'family_hit':
                continue
            y = [entry['validation'][name] * scale for entry in log]
            x = [entry['epoch'] for entry in log]
            ax.plot(x, y, style, color=color, label=label)
            ax.scatter([choice], [y[choice - 1]], s=65, color=color, zorder=5)
            ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 16])
            ax.set_xlabel('Epoch', labelpad=10)
            ax.grid(axis='y', color=GRID)
            ax.set_xlim(0.5, 16.5)
    a.legend(loc='upper right')
    b.legend(loc='lower right')
    b.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    export(fig, 'validation')


if __name__ == '__main__':
    progress()
    hand_gap()
    memory()
    if (BASE / 'asof/scores.csv').exists():
        calendar()
        train()
