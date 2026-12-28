"""Compare matrix peak locations with the archived field 2 and 9 chains."""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'python'))
from step6_theory import layout

DATA = ROOT / 'results'
INK = '#182c41'
COLORS = ['#225f88', '#ad455c']
GOLD = '#cf6a09'
mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 13, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#52697b', 'axes.linewidth': .8,
    'xtick.color': INK, 'ytick.color': INK, 'axes.axisbelow': True
})


def gap(v):
    return v['pos1'] - v['pos2']


def data(i):
    paths = [DATA / 'step8_theory/s9.json']

    if i == 2:
        paths = [DATA / 'step12/peaks' / f'matrix_2_256_{m}_L20.json'
                 for m in ['low', 'high']]

    peaks = []

    for path in paths:
        row = json.loads(path.read_text())
        assert row['rising'] == 0
        state = layout(np.array(row['w']), 20)
        peaks.append((state['kurt_mean'], gap(state)))

    traces = []

    for kind in ('prolate', 'oblate'):
        name = f'B_N256_seed{i}_l2{kind}_0.npz'
        with np.load(DATA / 'step8' / name) as z:
            k = z['kurt_fixed64'][1000:].reshape(-1, 50).mean(axis=1)
            w = z['coef'][100:].astype(float)

        g = np.array([gap(layout(v, 16)) for v in w])
        traces.append(np.c_[k, g.reshape(-1, 5).mean(1)])

    return np.array(peaks), np.array(traces)


def main():
    fig = plt.figure(figsize=(10.4, 5.15))
    fig.text(.047, .92, r'Which predicted states did the chains visit '
             r'at $N=256$?', fontsize=20, weight='bold')
    fig.text(.048, .858, 'Each point represents 50 consecutive moves. '
             'The vertical axis compares vorticity at opposite ends '
             'of the positive quadrupole axis.', fontsize=12.4,
             color='#455f74')

    keys = [Line2D([], [], marker=m, ms=6, ls='', color=c, label=label)
            for m, c, label in zip(['o', '^'], COLORS,
                                   ['Prolate start', 'Oblate start'])]
    keys.append(Line2D([], [], marker='*', ms=14, ls='', color=GOLD,
                       label='Matrix entropy maximum'))
    fig.legend(handles=keys, loc='center', bbox_to_anchor=(.5, .783),
               ncol=3, frameon=False, handletextpad=.35, columnspacing=2)
    rows = []

    for j, i in enumerate([2, 9]):
        peaks, traces = data(i)
        ax = fig.add_axes([.096 + .467 * j, .19, .395, .459])
        ax.set_title(f'Field {i}', loc='left', weight='bold', pad=8)
        ax.set_ylim(-.06, .966)
        ax.set_yticks([0, .2, .4, .6, .8])
        ax.grid(color='#dce4eb', lw=.7)
        ax.set_xlabel('Smoothed vorticity kurtosis', labelpad=5)

        for h, ((x, y), m) in enumerate(zip(traces.transpose(0, 2, 1),
                                            ['o', '^'])):
            ax.scatter(x, y, marker=m, color=COLORS[h], s=27, alpha=.68,
                       edgecolors='white', linewidths=.35)
            for b, (k, g) in enumerate(zip(x, y)):
                rows.append([i, ['prolate', 'oblate'][h], 1050 + b * 50, k, g])

        for x, y in peaks:
            ax.scatter(x, y, marker='*', s=285, color=GOLD, edgecolor='white',
                       linewidth=.8, zorder=5)
            rows.append([i, 'matrix', '', x, y])

        style = dict(fontsize=12, weight='bold', color=INK)

        if i == 2:
            ax.set_ylabel('Positive-vortex gap')
            ax.set_xlim(5.62, 6.17)
            ax.text(6.08, .82, 'Higher state', ha='right', **style)
            ax.annotate('Lower state', xy=(5.791, .009),
                        xytext=(5.939, .188), **style,
                        arrowprops=dict(arrowstyle='->', color=INK))
            ax.set_xticks([5.65, 5.75, 5.85, 5.95, 6.05, 6.15])
        else:
            ax.set_xlim(6.35, 6.71)
            ax.set_xticks([6.4, 6.5, 6.6, 6.7])
            ax.annotate('Late oblate samples', xy=(6.447, .093),
                        xytext=(6.51, .24), color=COLORS[1], fontsize=12.2,
                        arrowprops=dict(arrowstyle='->', color=COLORS[1]))

    fig.text(.048, .038, 'Each chain contributed 3,000 moves after '
             'burn-in. These two observables alone cannot identify '
             'equilibrium probabilities.', fontsize=11.8, color='#455f74')
    fig.savefig(HERE / 'modes.png', dpi=200)
    plt.close(fig)

    with (HERE / 'modes.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['field', 'series', 'end_move', 'kurtosis', 'gap'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()

