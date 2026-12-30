"""Show relative entropy and sensitivity to Gaussian fluctuations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from field11_rank import BASE, COLORS, INK

GRAY = '#516875'
GRID = '#e0e6ea'


def margins(ax, frame, old, new, limits):
    data = frame[frame.N.between(*limits)]
    table = data.pivot(index='N', columns='branch',
                       values=['entropy', 'score'])
    ax.axhline(0, color='#8a9aa4', lw=1.2)
    color = COLORS[new]

    for metric, line, marker, tint in [('entropy', '-', 'o', color),
                                       ('score', '--', 's', GRAY)]:
        gap = table[metric][new] - table[metric][old]
        ax.plot(gap.index, gap, ls=line, marker=marker, color=tint, ms=5.5,
                lw=2, mfc=tint if metric == 'entropy' else 'white')

    ax.set_title(f'{new} minus {old}', color=color, loc='left',
                 fontsize=12, weight='bold', pad=10)
    ax.set_xticks(range(limits[0], limits[1] + 1, 2))
    ax.set_xlim(limits[0] - .3, limits[1] + .3)
    ax.set_xlabel('Matrix resolution N')
    ax.grid(axis='y', color=GRID)


def plot():
    frame = pd.read_csv(BASE / 'entropy_L20.csv')
    assert frame.complete.all()
    plt.rcParams.update({'font.size': 10.5, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(11.2, 8.2))
    grid = fig.add_gridspec(2, 2, left=.09, right=.955, top=.855, bottom=.115,
                            height_ratios=(1.9, 1), hspace=.60, wspace=.23)
    ax = fig.add_subplot(grid[0, :])
    left = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[1, 1])
    fig.text(.09, .94, 'Field 11    |    Relative matrix entropy',
             fontsize=18, weight='bold')
    fig.text(.09, .895, 'Zero marks the highest entropy among the tracked '
             'maxima at each resolution.   Harmonic cutoff 20.', color=GRAY)
    ax.axhline(0, color='#94a5ad', lw=1)

    for name in 'XABCD':
        d = frame[frame.branch == name]
        color = COLORS[name]
        ax.plot(d.N, d.gap, lw=2.1, marker='o', ms=5, mec='white', mew=.65,
                color=color, label=name, ls='--' if name == 'X' else '-')

    for n, name in [(129, 'X'), (199, 'A'), (243, 'B')]:
        ax.text(n, .7, f'{name} leads', ha='center', weight='bold',
                color=COLORS[name], fontsize=11)

    for n, name, offset in [(140, 'A', (-9, -5)), (185, 'X', (-6, -13)),
                            (178, 'C', (-10, 0)), (233, 'D', (-9, -12))]:
        y, = frame.loc[(frame.N == n) & (frame.branch == name), 'gap']
        ax.annotate(name, (n, y), xytext=offset, textcoords='offset points',
                    fontsize=12, color=COLORS[name], weight='bold',
                    va='center', ha='center')

    ax.set(xticks=np.arange(96, 257, 16), xlim=(94, 258), ylim=(-16, 1.8),
           ylabel=r'$N^2\,(S - S_{\mathrm{max}})$',
           xlabel='Matrix resolution N')
    ax.grid(axis='y', color=GRID)
    ax.legend(loc='lower left', ncol=5, frameon=False, columnspacing=1.2)
    margins(left, frame, 'X', 'A', (168, 176))
    margins(right, frame, 'A', 'B', (223, 234))
    left.set_ylabel('Difference in log weight')

    for panel in (ax, left, right):
        panel.set_axisbelow(True)
        panel.spines[['left', 'bottom']].set_color('#b7c3ca')
        panel.tick_params(length=0, pad=6)

    fig.text(.09, .035, 'Lower panels    •    Solid circles show entropy '
             'differences. Open squares include the Gaussian fluctuation '
             'correction.', fontsize=10, color=GRAY)

    for ext in ('pdf', 'png'):
        fig.savefig(BASE / f'relative_entropy.{ext}', dpi=150)


if __name__ == '__main__':
    plot()
