"""Compare retained traces with the distribution over each final 1,000."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
INK, GRAY = '#192f41', '#486074'
BLUE, RED = '#215d83', '#ac4258'
BG = '#eaf2f4'

mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 12.5, 'axes.labelcolor': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': GRAY, 'axes.linewidth': .7,
    'xtick.color': INK, 'ytick.color': INK, 'axes.axisbelow': True
})


def draw_row(fig, field, y, title, limits, ticks):
    with np.load(HERE / f'field{field}.npz') as a:
        v = a['x'][:, :, 0 if field == 11 else 3]

    ax = fig.add_axes([.107, y, .50, .169])
    dist = fig.add_axes([.699, y, .254, .182])
    stop = v.shape[1] * 10 + 1000
    midpoints = np.arange(1055, stop, 100)
    ax.set_title(title, fontsize=14, loc='left', weight='bold', pad=7)
    ax.axvspan(stop - 1000, stop, color=BG, zorder=0)
    dist.set_facecolor(BG)

    for j, color in enumerate([BLUE, RED]):
        group = v[j::2]

        for index, trace in enumerate(group):
            means = trace.reshape(-1, 10).mean(1)
            line = '-' if index == 0 else (0, (4, 2))
            ax.plot(midpoints, means, color=color, ls=line, lw=1.6)

        tail = group[:, -100:].ravel()
        bins = np.linspace(*limits, 26)
        assert tail.min() >= bins[0] and tail.max() <= bins[-1]
        counts = np.histogram(tail, bins)[0]
        dist.stairs(counts, bins, color=color, fill=True, alpha=.21)
        dist.stairs(counts, bins, color=color, lw=1.4)

    ax.set_xlim(1000, stop)
    ax.set_xticks(np.arange(1000, stop + 1, 1000))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='y', color='#dbe3e8', lw=.68)
    ax.set(ylim=limits, yticks=ticks)
    dist.set(xlim=limits, xticks=ticks, yticks=[])
    dist.spines['left'].set_visible(False)
    dist.margins(y=.12)

    if field == 11:
        ax.set_xlabel('Production move', labelpad=4)
        dist.set_xlabel('Value of the quantity at left', labelpad=4)


def main():
    fig = plt.figure(figsize=(10.4, 8.2))
    fig.text(.049, .946, r'Other candidate splits at $N=256$', fontsize=21,
             weight='bold')
    fig.text(.05, .905, 'The first 1,000 production moves are omitted. '
             'Shading marks the final 1,000 moves of each chain.', color=GRAY)

    keys = [Line2D([], [], color=c, lw=2, label=k) for c, k in
            [(BLUE, 'Prolate start'), (RED, 'Oblate start')]]
    fig.legend(handles=keys, loc='center', bbox_to_anchor=(.78, .951),
               ncol=2, columnspacing=1.3, frameon=False, handlelength=1.8)
    fig.text(.699, .841, 'Final 1,000 moves', weight='bold', fontsize=14)

    draw_row(fig, 9, .66, 'Field 9     Positive-vortex gap', (0, .8),
             [0, .2, .4, .6, .8])
    draw_row(fig, 7, .407, 'Field 7     Positive-vortex gap', (0, .25),
             [0, .05, .10, .15, .20, .25])
    draw_row(fig, 11, .157, 'Field 11   Kurtosis', (9.4, 10.1),
             [9.4, 9.6, 9.8, 10.0])
    fig.text(.05, .041, 'Lines show 100-move averages. Histograms use '
             'every tenth move. Dashed lines show the second pair of chains '
             'in field 11.', fontsize=11.7, color=GRAY)
    fig.savefig(HERE / 'other-fields.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()

