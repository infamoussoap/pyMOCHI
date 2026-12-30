"""Build the manuscript comparisons from the standardized chains and tables."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator, PercentFormatter

import plot_field15 as visits
import plot_maps as maps
from plot_comparison import INK, MATRIX, _export, _frame, _identity, _pair
from production_flows import OUTPUT, forecasts, paths
from structure import _lines, _paired

FIGURES = OUTPUT / 'figures'
SIZES = (32, 48, 64, 96, 128, 256)
VALUES = ['sample', 'matrix', 'mrs']


def _draws(n, field, key):
    chains = []

    for path in paths('B', n, field):
        with np.load(path) as chain:
            chains.append(chain[key].astype(float))

    data = np.stack(chains)
    expected = (8, 1000, 288) if key == 'coef' else (8, 10000)
    assert data.shape == expected

    return data


def _maps():
    flows = []
    axes = np.array([[1, -1, 0], [1, 1, 0]]) / np.sqrt(2)
    basis = maps._basis(np.vstack([axes, -axes]))

    for n, field, *_ in maps.CASES:
        samples = _draws(n, field, 'coef').reshape(-1, 288)
        theory = forecasts('B', n, field)
        data = [samples]

        for model in ['matrix', 'mrs']:
            data.append(np.array(theory[model]['w'])[None, :288])

        for coefficients in data:
            aligned, gap, _, _ = maps.align(coefficients)
            assert gap.min() > 1e-6

            mean = aligned.mean(axis=0)
            flows.append(mean)
            print(n, field, 'axis values', (basis @ mean).round(5))

    maps._figure(np.array(flows), FIGURES / 'maps.pdf')


def _field15():
    data = []

    for n in visits.SIZES:
        draws = _draws(n, 15, 'kurt_fixed64')
        peaks = visits._maxima(n)
        counts, edges = np.histogram(draws, bins=visits.EDGES)
        assert counts.sum() == draws.size

        groups = [draws]

        if n == 96:
            kernel = np.ones(50) / 50
            high = np.array([np.convolve(x, kernel, 'valid')
                             for x in draws]) > 7.75
            center = draws[:, 25:-24]
            groups = [center[~high], center[high]]

        stats = [(x.mean(), x.std(ddof=1)) for x in groups]
        density = counts / (draws.size * np.diff(edges))
        data.append((peaks['matrix'], peaks['mrs'][0], stats, density))
        print(n, 'field 15', peaks, np.round(stats, 5))

    visits._plot(data, FIGURES / 'field15.pdf')


def _size_axis(ax):
    ax.set_xscale('log', base=2)
    ax.set_xlim(29, 280)
    ax.set_xticks(SIZES, labels=SIZES)
    ax.xaxis.set_minor_locator(NullLocator())


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', frameon=False, ncol=3,
               handlelength=2.7, columnspacing=2.6, handletextpad=0.7)


def _resolution(means):
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.9))
    fig.subplots_adjust(left=.095, right=.986, top=.935, bottom=.175,
                        wspace=.33, hspace=.43)
    panels = [('positive', 'Positive vortex', 'Maximum vorticity', (1, 2.25)),
              ('negative', 'Negative vortex', 'Minimum vorticity', (-2, -.75)),
              ('share_l2', 'Energy in degree two', 'Share of total energy',
               (.83, 1)),
              ('odd_aligned', 'Antipodal asymmetry', 'Odd RMS / total RMS',
               (-.012, .2))]

    for j, ax in enumerate(axes.flat):
        key, title, label, limits = panels[j]
        values = means.loc[key, VALUES].reindex(SIZES).to_numpy()
        _frame(ax, f'({chr(97 + j)})  {title}')
        _size_axis(ax)
        ax.axvspan(86, 143, fc='#eff3f6', zorder=-1)
        _lines(ax, values, SIZES)
        ax.set(ylim=limits, ylabel=label)

        if j >= 2:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_xlabel(r'Matrix size $N$', labelpad=2)
        else:
            ax.set_yticks(np.linspace(*limits, 6))

    _legend(fig, axes[0, 0])
    fig.savefig(FIGURES / 'resolution.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def _predictions(kurtosis, chains):
    values = kurtosis.loc[256, VALUES]
    x, matrix, mrs = values.to_numpy().T
    by_field = chains.query("family == 'B' and N == 256")
    samples = by_field.groupby('field').kurt_fixed64
    np.testing.assert_allclose(samples.mean(), x)

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    fig.subplots_adjust(left=.075, right=.99, top=.90, bottom=.244, wspace=.34)
    _frame(left, r'(a)  Forecasts at $N=256$')
    _identity(left, (2, 11.6))
    _pair(left, x, matrix, mrs)
    left.set(xticks=range(2, 12, 2), yticks=range(2, 12, 2),
             xlabel='Sampled kurtosis', ylabel='Predicted kurtosis')

    _frame(right, '(b)  Matrix prediction errors')
    right.axhline(0, lw=.8, color='#687485')
    spread = np.stack([samples.max() - x, x - samples.min()])
    right.errorbar(values.index, matrix - x, yerr=spread, fmt='o', ms=3.7,
                   color=MATRIX, elinewidth=.9, capsize=1.7)
    right.set(xlim=(.3, 16.7), xticks=values.index, xlabel='Initial field',
              ylabel='Predicted minus sampled')
    right.tick_params(axis='x', labelsize=7.7)
    _export(fig, FIGURES / 'predictions.pdf')


def _sizes(kurtosis, means):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    fig.subplots_adjust(left=.074, right=.99, top=.9, bottom=.244, wspace=.35)
    _frame(left, '(a)  Mean over 16 fields')
    _size_axis(left)
    values = means.loc['kurt_fixed64', VALUES].reindex(SIZES)
    _lines(left, values.to_numpy(), SIZES)
    left.set(ylabel='Smoothed kurtosis', xlabel=r'Matrix size $N$')

    delta = kurtosis.loc[128, VALUES] - kurtosis.loc[96, VALUES]
    _frame(right, r'(b)  Change from $N=96$ to $128$')
    _identity(right, (-.94, 1.04))
    _pair(right, *delta.to_numpy().T)
    right.set(xlabel='Change in sampled kurtosis',
              ylabel='Change in predicted kurtosis')

    for field, offset in [(4, (-10, -1)), (11, (5, 1)), (15, (4, 3))]:
        xy = delta.loc[field, ['sample', 'matrix']]
        right.annotate(str(field), xy=tuple(xy), xytext=offset, color=MATRIX,
                       textcoords='offset points', fontsize=8.5)

    _legend(fig, left)
    fig.savefig(FIGURES / 'sizes.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def main():
    plt.switch_backend('Agg')
    FIGURES.mkdir(exist_ok=True)
    fields = pd.read_csv(OUTPUT / 'fields.csv').query("family == 'B'")
    means = pd.read_csv(OUTPUT / 'summary.csv')
    means = means.query("family == 'B' and scope == 'all'")
    means = means.set_index(['metric', 'N']).sort_index()
    kurtosis = fields.query("metric == 'kurt_fixed64'")
    kurtosis = kurtosis.set_index(['N', 'field']).sort_index()
    chains = pd.read_csv(OUTPUT / 'chain_checks.csv')

    errors = []
    metrics = ['positive', 'negative', 'energy', 'pattern']

    for model in ('matrix', 'mrs'):
        table = fields.query('N == 128').pivot(index='field', columns='metric',
                                               values=model + '_error')
        errors.append(table[metrics].to_numpy())

    mpl.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 9,
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .55, 'axes.edgecolor': INK,
                         'text.color': INK, 'axes.labelcolor': INK})
    _paired({128: errors}, FIGURES / 'paired.pdf')
    _resolution(means)
    _predictions(kurtosis, chains)
    _sizes(kurtosis, means)
    _maps()
    _field15()


if __name__ == '__main__':
    main()
