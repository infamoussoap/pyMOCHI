"""Show when the low-kurtosis peak disappears in the eight saved chains."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
INK = '#1b3043'
GRAY = '#475d70'
BLUE = '#2b607f'
RED = '#a23a54'
LIGHT = '#c8e0ec'
PINK = '#e49aae'
GRID = '#dbe3ea'

mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 13, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': GRAY, 'axes.linewidth': .75,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .7,
    'ytick.major.width': .7, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True,
    'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42
})


def trace(fig, k):
    ax = fig.add_axes([.088, .56, .858, .264])
    v = k.reshape(8, -1, 100).mean(axis=2)
    x = np.arange(50.5, 14000, 100)
    ax.set_xlim(0, 14000)
    ax.set_ylim(7.42, 8.285)
    ax.set_xticks([0, 3000, 5000, 7000, 9000, 11000, 14000])
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_yticks([7.5, 7.7, 7.9, 8.1])
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.set_ylabel('Mean kurtosis')
    ax.set_xlabel('Production moves after tuning')
    ax.axvspan(0, 3000, color='#eff1f4', zorder=0)
    ax.axvspan(11000, 14000, color='#e3f2ee', zorder=0)

    for edge in [3000, 11000]:
        ax.axvline(edge, color='#8699a8', ls=(0, (3, 3)), lw=1)

    ax.text(1500, 8.203, 'Original burn-in', color=GRAY, ha='center')
    ax.text(12500, 8.203, 'Final 3,000', color='#286451', ha='center')

    for line in v[1:]:
        ax.plot(x, line, color=BLUE, lw=1.13, alpha=.57)

    ax.plot(x, v[0], color=RED, lw=2.05)
    ax.annotate('Late transition', (10000, 7.82), xytext=(8350, 7.77),
                ha='center', color=RED, weight='bold',
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.05))

    keys = [Line2D([], [], lw=2.1, color=RED, label='Prolate chain 0'),
            Line2D([], [], lw=1.6, color=BLUE, label='Other seven chains')]
    fig.legend(handles=keys, ncol=2, loc='center', bbox_to_anchor=(.5, .862),
               columnspacing=2.3, fontsize=12.5)


def histograms(fig, k):
    bins = np.arange(294, 334) / 40
    assert k.min() >= bins.min() and k.max() <= bins.max()

    for i, cut in enumerate([3000, 7000, 11000]):
        ax = fig.add_axes([.088 + .298 * i, .153, .261, .218])
        v = k[:, cut:]
        a, b = [np.histogram(xx, bins)[0] / v.size / np.diff(bins)
                for xx in (v[0], v[1:])]
        total = a + b
        np.testing.assert_allclose(np.dot(total, np.diff(bins)), 1)
        ax.stairs(b, bins, fill=True, facecolor=LIGHT, edgecolor=BLUE, lw=1)
        ax.stairs(total, bins, baseline=b, fill=True, facecolor=PINK,
                  edgecolor=RED, lw=.9)
        ax.set(xlim=(7.35, 8.30), ylim=(0, 7.25), yticks=[0, 2, 4, 6],
               xticks=[7.4, 7.6, 7.8, 8, 8.2])
        ax.grid(axis='y', lw=.65, color=GRID)
        ax.set_title(f'Drop {cut:,} moves', loc='left', color=INK,
                     fontsize=14, weight='bold', pad=9)
        ax.text(.047, .83, f'Mean {v.mean():.3f}', transform=ax.transAxes,
                weight='bold', color=INK)
        below = (v < 7.75).mean()
        ax.text(.047, .68, f'{below:.1%} below 7.75',
                transform=ax.transAxes, color=GRAY, fontsize=11.8)

        if i == 0:
            ax.set_ylabel('Pooled density')
        elif i == 1:
            ax.set_xlabel('Smoothed vorticity kurtosis', labelpad=6)


def main():
    with np.load(HERE / 'traces.npz') as d:
        k, ids = d['k'], d['names']
        assert ids[0] == 'prolate_0'

    fig = plt.figure(figsize=(10.4, 7.6))
    title = r'Field 15 at $N=256$  |  One chain drives the lower peak'
    fig.text(.046, .943, title, fontsize=19, weight='bold')
    fig.text(.047, .9, 'Traces show 100-move averages. The histograms '
             'use every retained move and the same bins for all three cuts.',
             color=GRAY)

    trace(fig, k)
    histograms(fig, k)
    fig.text(.047, .029, 'Shading in each histogram separates the delayed '
             'chain from the other seven. The 7.75 threshold is descriptive.',
             color=GRAY, fontsize=11.8)
    fig.savefig(HERE / 'burn-in.png', dpi=200)
    plt.close(fig)

    with (HERE / 'chain_means.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        fields = ['chain', 'discard', 'moves_left', 'mean', 'below_775']
        writer.writerow(fields)

        for cut in (3000, 5000, 7000, 9000, 10000, 11000):
            for name, v in zip(ids, k[:, cut:]):
                count = (v < 7.75).sum()
                writer.writerow([name, cut, v.size, v.mean(), count])


if __name__ == '__main__':
    main()

