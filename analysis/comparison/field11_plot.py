"""Summarize the matrix entropy maxima and production HMC block matches."""

import json

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from field11_starts import OUT

LABELS = json.loads((OUT / 'peaks.json').read_text())
KEY = dict(zip(LABELS, 'ABCD'))
COLORS = ['#235590', '#007970', '#9b447c', '#b94e18']
INK = '#182934'


def summary():
    rows = []

    for suffix in ('_L20', '_L20_L32'):
        for label in LABELS:
            data = json.loads((OUT / f'{label}{suffix}.json').read_text())
            assert data['transverse_top'] < -1e-3
            assert max(abs(x) for x in data['tangent_top'][:3]) < 1e-7
            row = dict(peak=KEY[label], source=label)

            for key in ('cutoff', 'kurt_mean', 'share2', 'S', 'fluct',
                        'transverse_top', 'residual', 'energy_error',
                        'momentum', 'field_error', 'response_error'):
                row[key] = data[key]

            rows.append(row)

    frame = pd.DataFrame(rows)
    best = frame.groupby('cutoff').S.transform('max')
    frame['relative_entropy_N2'] = frame.S - best
    frame.to_csv(OUT / 'summary.csv', index=False)
    print(frame.to_string(index=False))
    return frame[frame.cutoff == 20]


def plot(peaks):
    blocks = pd.read_csv(OUT / 'blocks.csv')
    blocks['peak'] = blocks.closest.map(KEY)
    assert len(blocks) == 80 and not blocks.peak.isna().any()
    table = blocks.pivot(index='chain', columns='block', values='peak')
    order = ['prolate_2', 'prolate_0', 'oblate_0', 'oblate_2',
             'prolate_1', 'prolate_3', 'oblate_3', 'oblate_1']
    table = table.loc[order]
    letters = table.to_numpy()
    codes = np.array([[ord(k) - 65 for k in row] for row in letters])

    plt.rcParams.update({'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.35))
    fig.subplots_adjust(.075, .18, .97, .78, wspace=.35)
    fig.text(.075, .925, 'Field 11 at N = 256    |    Four local maxima',
             fontsize=17, weight='bold')
    ax.set_title('Smoothed vorticity and energy', loc='left', pad=12,
                 fontsize=13, weight='bold')
    bx.set_title('Nearest flow pattern in each chain', loc='left', pad=12,
                 fontsize=13, weight='bold')

    for (_, row), color in zip(peaks.iterrows(), COLORS):
        block = blocks[blocks.peak == row.peak]
        ax.scatter(100 * block.share, block['kurtosis'], color=color,
                   alpha=.52, s=29, edgecolor='none')
        x, y = 100 * row.share2, row.kurt_mean
        ax.scatter(x, y, marker='D', edgecolor=INK, linewidth=1.4,
                   s=100, color='white', zorder=3)
        ax.annotate(row.peak, (x, y), xytext=(0, 13), fontsize=12,
                    textcoords='offset points', ha='center', weight='bold',
                    color=color, bbox=dict(fc='white', ec='none', pad=.4))

    handles = [Line2D([], [], marker='D', ls='', color=INK, mfc='white',
                      label='Matrix maximum'),
               Line2D([], [], marker='o', ls='', color='#697986',
                      label='HMC block mean')]
    ax.legend(handles=handles, loc='center', frameon=False, ncol=2,
              fontsize=10, handletextpad=.4, columnspacing=1)
    ax.set(xlim=(75, 79.35), ylim=(9.68, 11),
           xlabel='Energy in degree 2 (%)', ylabel='Smoothed kurtosis')
    ax.set_axisbelow(True)
    ax.grid(color='#e6ebed')
    bx.imshow(codes, cmap=ListedColormap(COLORS), vmin=0, vmax=3,
              aspect='auto', interpolation='nearest')

    for (i, j), peak in np.ndenumerate(letters):
        bx.text(j, i, peak, ha='center', va='center', color='white',
                weight='bold', fontsize=10)

    bx.set_xticks(range(10), range(1, 11))
    bx.set_yticks(range(8), [s.replace('_', ' ').title() for s in order])
    bx.set_xticks(np.arange(.5, 9), minor=True)
    bx.set_yticks(np.arange(.5, 7), minor=True)
    bx.grid(which='minor', color='white', lw=1.7)
    bx.tick_params(which='both', length=0, pad=7)
    bx.spines[['left', 'bottom']].set_visible(False)
    bx.set_xlabel('Retained iterations (thousands, block end)')
    note = ('A is the archived solution. Each block uses 1,000 draws and '
            '100 saved flows. Colors indicate the closest aligned flow.')
    fig.text(.075, .033, note, color='#496070', fontsize=10)

    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'field11.{ext}', dpi=170)


if __name__ == '__main__':
    plot(summary())
