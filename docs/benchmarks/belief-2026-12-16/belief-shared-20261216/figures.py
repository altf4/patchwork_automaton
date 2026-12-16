"""Held-out figures from paired aggregate CSVs only."""

from training import (
    ROOT,
    INK,
    TEXT,
    GRID,
    TEAL,
    PURPLE,
    GOLD,
    output,
    plt,
    np,
    csv,
    PercentFormatter,
    Line2D,
)


def table(name):
    with (ROOT / name).open() as fp:
        return list(csv.DictReader(fp))


def scores(section):
    return {(r['group'], r['turn'], r['arm']): r for r in table(section + '/scores.csv')}


def title(fig, heading, note):
    fig.text(0.035, 0.95, heading, fontsize=20, weight='bold', color=INK)
    fig.text(0.036, 0.91, note, fontsize=11, color=TEXT)


def hands():
    data = scores('hands')
    rows = [
        ('random', 'Random compatible main and deal', TEXT),
        ('history', 'Original belief model', TEXT),
        ('separate', 'Two separate models', GOLD),
        ('joint', 'Joint model', TEAL),
        ('given_uniform', 'True main, uniform deal', PURPLE),
        ('joint_inventory', 'True inventory, predicted deck vector', PURPLE),
        ('given_joint', 'True main, joint decoder', PURPLE),
    ]
    fig = plt.figure(figsize=(11.8, 7.2))
    title(
        fig,
        'Hand recovery with different deck information',
        '12,000 held-out matches   /   64 sampled worlds per position   /   Repeated copies count by card name',
    )
    ax = fig.add_axes([0.356, 0.17, 0.423, 0.635])
    ax.set_ylim(-0.65, 6.65)
    ax.set_xlim(0, 0.35)
    ax.set_xticks(np.arange(0, 0.36, 0.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([])
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('Mean fraction of hand recovered', labelpad=9)
    ax.axhline(2.5, color=GRID, lw=1.3, xmin=-0.75, xmax=1.45, clip_on=False)
    transform = ax.get_yaxis_transform()
    for x, text, ha in [
        (-0.75, 'Information available', 'left'),
        (1.16, 'Recovery', 'right'),
        (1.44, 'Brier ↓', 'right'),
    ]:
        ax.text(x, 6.9, text, transform=transform, ha=ha, weight='bold', fontsize=10.5)
    for i, (arm, label, color) in enumerate(rows):
        row = data['all', 'all', arm]
        y = 6 - i
        score = float(row['matched'])
        loss = float(row['count_score'])
        weight = 'bold' if arm in ('joint', 'given_joint') else 'normal'
        ax.text(
            -0.75, y, label, va='center', fontsize=11, color=INK, transform=transform, weight=weight
        )
        ax.barh(y, score, height=0.41, color=color)
        ax.text(
            1.16,
            y,
            f'{score:.2%}',
            transform=transform,
            va='center',
            ha='right',
            weight=weight,
            fontsize=11,
        )
        ax.text(
            1.44,
            y,
            f'{loss:.5f}',
            transform=transform,
            va='center',
            ha='right',
            weight=weight,
            fontsize=11,
        )
    fig.text(
        0.036,
        0.038,
        'The last three rows use the true main for diagnostics. The inventory-only test leaves the learned deck vector at its public guess.',
        color=TEXT,
        fontsize=10,
    )
    output(fig, 'hand-recovery')


def differences():
    data = scores('hands')
    delta = {
        (r['group'], r['turn']): r
        for r in table('hands/paired.csv')
        if r['arm'] == 'joint' and r['reference'] == 'separate' and r['metric'] == 'matched'
    }
    labels = [
        ('all', 'all', 'All positions'),
        ('all', '1-3', 'Game turns 1–3'),
        ('all', '4-6', 'Game turns 4–6'),
        ('all', '7+', 'Game turns 7+'),
        ('first', 'all', 'Game one'),
        ('later', 'all', 'Later games'),
        ('one_card', 'all', 'One card in hand'),
        ('new', 'all', 'Unseen main'),
    ]
    fig = plt.figure(figsize=(12.2, 7.15))
    title(
        fig,
        'Change in hand recovery after joint training',
        'Paired differences against the separate models   /   95% intervals clustered by match',
    )
    ax = fig.add_axes([0.48, 0.155, 0.35, 0.632])
    ax.set_ylim(-0.5, len(labels) - 0.5)
    extent = max(
        abs(100 * float(delta[scope, turn][k]))
        for scope, turn, _ in labels
        for k in ('low', 'high')
    )
    scale = max(0.25, np.ceil(4 * extent) / 4)
    ax.set_xlim(-scale, scale)
    ax.set_xticks(np.linspace(-scale, scale, 5))
    ax.set_xticklabels([f'{v:+.2f}' if v else '0' for v in np.linspace(-scale, scale, 5)])
    ax.set_yticks([])
    ax.set_xlabel('Joint minus separate, percentage points', labelpad=9)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.axvline(0, color=TEXT, lw=1.15)
    xa = ax.get_yaxis_transform()
    for x, text, align in [
        (-1.27, 'Positions', 'left'),
        (-0.59, 'Matches', 'right'),
        (-0.31, 'Separate', 'right'),
        (-0.075, 'Joint', 'right'),
        (1.33, 'Change', 'right'),
    ]:
        ax.text(x, len(labels) - 0.2, text, transform=xa, weight='bold', ha=align, fontsize=10.5)
    for i, (scope, turn, label) in enumerate(labels):
        y = len(labels) - 1 - i
        row = delta[scope, turn]
        a, b = [float(data[scope, turn, arm]['matched']) for arm in ('joint', 'separate')]
        x, lo, hi = [100 * float(row[k]) for k in ('delta', 'low', 'high')]
        color = TEAL if lo > 0 else '#B14532' if hi < 0 else TEXT
        weight = 'bold' if i == 0 else 'normal'
        ax.plot([lo, hi], [y, y], lw=2.1, color=color)
        ax.plot([x], [y], marker='D' if i == 0 else 'o', ms=7, color=color)
        for xp, text, align in [
            (-1.27, label, 'left'),
            (-0.59, f'{int(row["n"]):,}', 'right'),
            (-0.31, f'{b:.2%}', 'right'),
            (-0.075, f'{a:.2%}', 'right'),
            (1.33, f'{x:+.2f} pp', 'right'),
        ]:
            ax.text(xp, y, text, transform=xa, va='center', ha=align, weight=weight, fontsize=10.7)
    fig.text(
        0.036,
        0.029,
        'Each position comes from a different match. Subgroups overlap. Intervals describe this run and do not include variation across training seeds.',
        color=TEXT,
        fontsize=9.5,
    )
    output(fig, 'paired')


def decks():
    data = scores('decks')
    turns = np.arange(1, 9)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.2))
    fig.subplots_adjust(left=0.081, right=0.97, top=0.718, bottom=0.266, wspace=0.186)
    title(
        fig,
        'Deck recognition over the course of game one',
        'One prediction at the first eligible end step of each opposing turn. Currently visible copies are excluded.',
    )
    series = [
        ('first', 'joint_match', TEAL, 'o', 'All game-one mains'),
        ('first_unseen', 'joint_match', PURPLE, 's', 'Main absent from training'),
        ('through_five', 'joint_match', GOLD, '^', 'Same games through turn 5'),
    ]
    for ax, (key, label) in zip(
        axes, [('recovered', 'Unconfirmed copies recovered'), ('exact', 'Entire main correct')]
    ):
        ax.set_axisbelow(True)
        ax.set_title(label, pad=13)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_xlim(0.75, 8.32)
        ax.set_ylim(-0.028, 1.037)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xticks(turns)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel('Completed opposing turns', labelpad=8)
        for scope, arm, color, symbol, _ in series:
            x = turns[:5] if scope == 'through_five' else turns
            y = [float(data[scope, str(t), arm][key]) for t in x]
            ax.plot(
                x,
                y,
                color=color,
                marker=symbol,
                ms=5.8,
                lw=2.3 if scope == 'first' else 1.85,
                ls='-' if scope != 'through_five' else '--',
            )
    legend = [
        Line2D(
            [], [], color=c, marker=m, lw=2, ls='--' if a == 'through_five' else '-', label=label
        )
        for a, b, c, m, label in series
    ]
    fig.legend(
        handles=legend,
        loc='lower left',
        bbox_to_anchor=(0.026, 0.085),
        ncol=3,
        frameon=False,
        fontsize=10.5,
    )
    n = [int(data['first', str(i), 'joint_match']['scored']) for i in turns]
    fig.text(
        0.036,
        0.048,
        'Games contributing at turns 1–8    ' + '    ·    '.join(f'{k:,}' for k in n),
        fontsize=10,
        color=TEXT,
    )
    output(fig, 'deck-turns')


if __name__ == '__main__':
    hands()
    differences()
    decks()
