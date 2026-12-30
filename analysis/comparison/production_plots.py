"""Draw production forecast errors and traces for cases with poor mixing."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from production_flows import OUTPUT

INK = '#203649'
TEAL = '#087a78'
ORANGE = '#b94c16'
PURPLE = '#694496'
plt.rcParams.update({'font.size': 10, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.edgecolor': '#becad0',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.axisbelow': True,
                     'axes.titlelocation': 'left', 'axes.titlecolor': INK,
                     'axes.titleweight': 600, 'axes.titlepad': 9,
                     'pdf.fonttype': 42})


def export(fig, filename):
    fig.savefig(OUTPUT / (filename + '.png'), dpi=170)
    fig.savefig(OUTPUT / (filename + '.pdf'))
    plt.close(fig)


def comparison():
    table = pd.read_csv(OUTPUT / 'summary.csv')
    vortex = table.query("family == 'B' and scope == 'all'")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    fig.subplots_adjust(left=.087, right=.952, top=.797, bottom=.16,
                        hspace=.53, wspace=.33)
    fig.text(.04, .934, 'Vortex fields   /   Mean prediction error',
             fontsize=17, weight=600)
    fig.text(.04, .88, 'All 16 fields at each resolution, including field 2.'
             '   Lower values indicate closer agreement.', fontsize=10)
    metrics = [('positive', 'Positive vortex'),
               ('negative', 'Negative vortex'),
               ('energy', 'Energy by degree'), ('pattern', 'Whole flow')]

    for ax, (key, label) in zip(axes.flat, metrics):
        rows = vortex[vortex.metric == key].sort_values('N')
        x = np.arange(len(rows))
        ax.grid(axis='y', color='#e3e8ea')
        ax.set_title(label)
        ax.tick_params(length=0, pad=6)

        for name, color, marker in [('Matrix', TEAL, 'o'),
                                    ('MRS', ORANGE, 's')]:
            vals = rows[name.lower() + '_mae'].to_numpy()
            ax.plot(x, vals, color=color, lw=2, marker=marker,
                    markersize=5, label=name)
            text = (f'{vals[-1]:.2%}' if key in ('energy', 'pattern')
                    else f'{vals[-1]:.3f}')
            ax.text(x[-1] + .19, vals[-1], text, color=color, va='center',
                    fontsize=9, weight=600)

        ax.set_xlim(-.12, 5.95)
        ax.set_ylim(0, rows.mrs_mae.max() * 1.13)
        ax.set_xticks(x, rows.N)

        if key in ('energy', 'pattern'):
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.966, .983), ncol=2, frameon=False)
    fig.text(.5, .073, 'Matrix resolution N', ha='center', weight=600)
    fig.text(.5, .024, 'Eight chains per field. The pooled estimates at '
             'N = 256 are sensitive to slow mixing, especially in fields '
             '2 and 11.', fontsize=9, ha='center')
    export(fig, 'forecast_errors')


def traces():
    table = pd.read_csv(OUTPUT / 'windows.csv')
    stats = pd.read_csv(OUTPUT / 'diagnostics.csv')
    stats = stats.query("family == 'B' and metric == 'kurt_fixed64'")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.1), sharex=True)
    fig.subplots_adjust(left=.09, right=.965, top=.825, bottom=.123, hspace=.5)
    fig.text(.048, .939, 'Where the chains disagree', fontsize=18, weight=600)
    fig.text(.048, .898, 'Smoothed kurtosis in consecutive blocks of 50 '
             'retained draws. Each line follows one chain.', fontsize=10)

    for ax, (n, field) in zip(axes, [(256, 2), (256, 11), (96, 15)]):
        data = table.query('N == @n and field == @field')
        row = stats.query('N == @n and field == @field').iloc[0]
        ax.set_title(f'Field {field}    ·    N = {n}')
        ax.text(.998, 1.076, rf'$\widehat{{R}}$ = {row.rhat:.3f}     '
                f'Bulk ESS = {row.bulk_ess:.1f}', transform=ax.transAxes,
                fontsize=10, ha='right')
        ax.grid(axis='y', color='#e4eaed')
        ax.tick_params(length=0)
        ax.set_xlim(0, 10000)

        for name, g in data.groupby('chain'):
            group = 'Prolate start' if 'prolate' in name else 'Oblate start'
            color = PURPLE if 'prolate' in name else TEAL
            ax.plot(g.end, g['kurtosis'], lw=.88, color=color, alpha=.78,
                    label=group)

    lines, labels = axes[0].get_legend_handles_labels()
    handles = dict(zip(labels, lines))
    fig.legend(handles.values(), handles, loc='upper right', ncol=2,
               bbox_to_anchor=(.98, .979), frameon=False)
    axes[-1].set_xlabel('Retained iteration', labelpad=9)
    fig.text(.5, .026, 'Each panel uses its own vertical scale. The '
             'diagnostics use all 10,000 retained draws in each of eight '
             'chains.', ha='center', fontsize=9)
    export(fig, 'mixing')


if __name__ == '__main__':
    comparison()
    traces()
