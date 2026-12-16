"""Export aggregate learning curves. No position-level data are required."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter, FormatStrFormatter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
INK = '#172D3B'
TEXT = '#415767'
TEAL = '#007769'
PURPLE = '#6359AE'
GOLD = '#AD540F'
GRID = '#DCE5E8'
plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'text.color': INK,
        'axes.labelcolor': TEXT,
        'xtick.color': TEXT,
        'ytick.color': TEXT,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.spines.bottom': False,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.titlesize': 12,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'lines.solid_capstyle': 'round',
    }
)


def read(name):
    return json.loads((ROOT / name).read_text())


def flatten(d, prefix=''):
    row = {}
    for k, v in d.items():
        if isinstance(v, dict):
            row.update(flatten(v, prefix + k + '_'))
        else:
            row[prefix + k] = v
    return row


def output(fig, name):
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (name + '.png'), dpi=155, facecolor='white')
    plt.close(fig)


def run():
    rows = read('fit/epochs.json')
    protocol = read('fit/protocol.json')
    curve = read('trajectory.json')
    chosen = min(rows, key=lambda r: r['score'])['epoch']
    steps = np.array([row['epoch'] for row in rows])
    available = np.array(sorted(int(k) for k in curve['epochs']))
    columns = []
    for row in rows:
        i = row['epoch']
        values = flatten(row)
        values.update(
            selected=i == chosen, fraction_covered=row['covered'] / protocol['training_positions']
        )
        if i in available:
            values.update(flatten(curve['epochs'][str(i)], 'panel_'))
        columns.append(values)
    with (ROOT / 'epoch-stats.csv').open('w', newline='') as fp:
        data = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in columns for k in row)))
        data.writeheader()
        data.writerows(columns)
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 10.3))
    fig.subplots_adjust(left=0.078, right=0.972, top=0.855, bottom=0.115, wspace=0.196, hspace=0.71)
    fig.text(0.03, 0.951, 'How the joint belief model learned', fontsize=21, weight='bold')
    fig.text(
        0.031,
        0.917,
        f'{len(rows)} epochs on Raytracer   /   {protocol["training_games"]:,} training games   /   The diamond marks the selected checkpoint at epoch {chosen}.',
        fontsize=11,
        color=TEXT,
    )
    evidence = [row['validation'] for row in rows]

    def panel(ax, title, meta, lines, fmt='%.3f', pcent=False, ref=None, epochs=steps):
        ax.set_title(title, pad=25)
        ax.text(0, 1.052, meta, transform=ax.transAxes, color=TEXT, fontsize=9.5)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0.65, len(steps) + 0.65)
        ax.set_xticks(steps if len(steps) < 10 else [1, *range(2, len(steps) + 1, 2)])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(
            PercentFormatter(1, decimals=1) if pcent else FormatStrFormatter(fmt)
        )
        if ref is not None:
            ax.axhline(ref, color=GOLD, ls=(0, (4, 3)), lw=1.8)
        for values, color in lines:
            ax.plot(epochs, values, lw=2.4, color=color, marker='o', markersize=4.5)
        if chosen in epochs:
            v = lines[0][0][np.where(epochs == chosen)[0][0]]
            ax.plot([chosen], [v], color=TEAL, marker='D', ms=9, mec='white', mew=1.4, zorder=5)
        ax.margins(y=0.17)

    panel(
        axes[0, 0],
        'Joint loss',
        'Training averages and validation end steps  ·  lower is better',
        [([v['loss'] for v in evidence], TEAL), ([r['train']['loss'] for r in rows], PURPLE)],
        fmt='%.1f',
    )
    panel(
        axes[0, 1],
        'Deck family accuracy',
        'Top prediction on the opposing end step',
        [([v['family_hit'] for v in evidence], TEAL)],
        pcent=True,
    )
    panel(
        axes[1, 0],
        'Deck copy Brier score',
        'Unconfirmed copies before catalogue calibration  ·  lower is better',
        [([v['count_brier'] for v in evidence], TEAL)],
    )
    uniform = evidence[0]['uniform']['nll']
    panel(
        axes[1, 1],
        'Hand log loss with the true main',
        f'First card in nats  ·  lower is better  ·  uniform baseline {uniform:.3f}',
        [([v['conditional']['nll'] for v in evidence], TEAL)],
    )
    for j, (target, title, meta) in enumerate(
        [
            (
                'matched',
                'Closed-list hand recovery',
                f'Fraction of hand recovered  ·  random baseline {curve["random"]["matched"]:.2%}',
            ),
            (
                'count_score',
                'Closed-list hand Brier score',
                '64 draws per position  ·  lower is better',
            ),
        ]
    ):
        panel(
            axes[2, j],
            title,
            meta,
            [([curve['epochs'][str(k)]['closed'][target] for k in available], TEAL)],
            pcent=j == 0,
            ref=curve['reference'][target],
            epochs=available,
        )
        axes[2, j].set_xlabel('Epoch', labelpad=6)
    legend = [
        Line2D([], [], color=TEAL, marker='o', lw=2.2, label='Joint model on validation'),
        Line2D([], [], color=PURPLE, marker='o', lw=2.2, label='Joint model on training'),
        Line2D(
            [], [], color=GOLD, linestyle='--', lw=2.2, label='Previous two models on validation'
        ),
    ]
    fig.legend(
        handles=legend,
        loc='lower left',
        bbox_to_anchor=(0.025, 0.031),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.032,
        0.016,
        'Validation uses 68,882 end steps above. The bottom row tracks saved checkpoints on 2,048 matches with the previous calibration.',
        fontsize=9.5,
        color=TEXT,
    )
    output(fig, 'training')


if __name__ == '__main__':
    run()
