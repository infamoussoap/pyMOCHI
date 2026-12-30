"""Plot the four field 11 continuations in two rotation invariants."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/field11_branches'
COLORS = dict(A='#235590', B='#007970', C='#9b447c', D='#b94e18', X='#87949c')
INK = '#172f3e'


def plot():
    frame = pd.read_csv(OUT / 'paths.csv')
    plt.rcParams.update({'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6.6))
    fig.subplots_adjust(.105, .16, .945, .85, hspace=.16)
    fig.text(.105, .935, 'Field 11    |    Matrix entropy maxima',
             fontsize=17, weight='bold')
    fig.text(.105, .885, 'Continuation of the N = 128 and N = 256 solutions '
             'with harmonic cutoff 20', color='#486170')
    props = dict(weight='bold', fontsize=11, va='center')
    labels = dict(A=(0, 15), B=(-4, 15), C=(-34, 5), D=(18, 19))

    for name, color in COLORS.items():
        data = frame[frame.branch == name]
        n = data.N.to_numpy()
        y = data.kurt_mean.to_numpy()
        z = 100 * data.share2.to_numpy()
        style = dict(color=color, marker='o', ms=5, lw=2, mec='white', mew=.7)

        if name == 'X':
            style.update(lw=1.5, ls='--', ms=4)

        for ax, series in zip(axes, (y, z)):
            ax.plot(n, series, **style)

            if name == 'X':
                ax.scatter(n[-1], series[-1], marker='s', s=55,
                           color='#52636d', edgecolor='white', zorder=5)
                continue

            ax.scatter(n[0], series[0], s=66, color=color, edgecolor='white',
                       linewidth=1.1, zorder=5)
            shift = dict(C=-.035, D=.035, A=-.015, B=.015)
            offset = shift[name] if ax is axes[0] else 0.
            ax.text(258, series[-1] + offset, name, color=color, **props)

        if name == 'X':
            axes[0].annotate('X  185', (n[-1], y[-1]), xytext=(0, -15),
                             textcoords='offset points', ha='center',
                             color='#52636d', **props)
        else:
            axes[0].annotate(f'{name}  {n[0]}', (n[0], y[0]),
                             xytext=labels[name], textcoords='offset points',
                             ha='center', color=color, **props)

    axes[0].set(ylim=(9.69, 11.72), ylabel='Smoothed kurtosis')
    axes[1].set(ylim=(74.8, 79.4), ylabel='Energy in degree 2 (%)',
                xlabel='Matrix resolution N', xlim=(94, 263))
    axes[1].set_xticks(range(96, 257, 16))

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color='#e4e9ec', lw=.8)
        ax.spines[['left', 'bottom']].set_color('#b1bcc3')
        ax.tick_params(length=0, pad=6)

    fig.text(.105, .042, 'Large circles mark the first maxima on A–D. '
             'The square marks the last maximum on the gray branch X.',
             fontsize=10, color='#486170')

    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'branches.{ext}', dpi=155)


def endpoint():
    data = pd.read_csv(OUT / 'gray_endpoint.csv')
    data = data[(data.cutoff == 20) & (data.N >= 180)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    fig.subplots_adjust(.08, .235, .975, .75, wspace=.25)
    fig.text(.08, .90, 'Field 11    |    End of the gray branch',
             fontsize=16, weight='bold')
    axes[1].axhline(0, color='#91a2ac', lw=1.1)

    for name, key, marker, color in [('Maximum X', 'maximum', 'o', '#52636d'),
                                     ('Saddle', 'saddle', '^', '#bc521d')]:
        for ax, metric in zip(axes, ('k', 'curvature')):
            ax.plot(data.N, data[f'{key}_{metric}'], lw=2, color=color,
                    marker=marker, ms=7, mec='white', mew=.8, label=name)

    for ax, title in zip(axes, ('Smoothed kurtosis',
                                'Largest nonrotational curvature')):
        ax.set_title(title, loc='left', fontsize=12, pad=9, weight='bold')
        ax.set(xlim=(179.8, 186.3), xticks=range(180, 187),
               xlabel='Matrix resolution N')
        ax.axvspan(185, 186, color='#e4e9ec', zorder=-1)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e4e9ec')
        ax.spines[['left', 'bottom']].set_color('#b1bcc3')
        ax.tick_params(length=0, pad=6)

    axes[0].ticklabel_format(axis='y', useOffset=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.982, .982), ncol=2, frameon=False)
    fig.text(.08, .05, 'The shaded interval separates the last resolved '
             'pair at N = 185 from the local search at N = 186.   Cutoff 20.',
             fontsize=10, color='#486170')

    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'gray_endpoint.{ext}', dpi=150)


if __name__ == '__main__':
    plot()
    endpoint()
