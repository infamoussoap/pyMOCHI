"""Draw the manuscript panels for competing flows from saved results."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

from plot_comparison import INK, _frame
from plot_maps import align
from production_flows import DATA, OUTPUT, paths

FLOWS = DATA / 'field11_n256'
BRANCHES = DATA / 'field11_branches'
FIGURES = OUTPUT / 'figures'
COLORS = dict(A='#235590', B='#007970', C='#9b447c', D='#b94e18', X='#657986')


def _save(fig, name):
    fig.savefig(FIGURES / (name + '.pdf'), metadata={'CreationDate': None})
    plt.close(fig)


def _block_gaps(blocks, peaks):
    """Compare smoothed axis gaps using degrees 1 through 16 throughout."""
    rows = []

    for path in paths('B', 256, 11):
        with np.load(path) as data:
            coef = data['coef'].astype(float)

        _, _, pos, neg = align(coef)
        chain = path.stem.split('_l2')[1]

        samples = np.stack([pos, neg]).reshape(2, 10, -1)

        for i, pair in enumerate(samples.mean(axis=2).T):
            rows.append((chain, i + 1, *pair))

    gaps = pd.DataFrame(rows, columns=['chain', 'block', 'pos', 'neg'])
    blocks = blocks.merge(gaps, validate='one_to_one')
    assert len(blocks) == 80

    for i, row in peaks.iterrows():
        data = json.loads((FLOWS / f'{row.source}_L20.json').read_text())
        _, _, pos, neg = align(np.array(data['w'])[None, :288])
        peaks.loc[i, ['pos', 'neg']] = [pos.item(), neg.item()]

    print(peaks[['peak', 'pos', 'neg']].round(5))
    print(blocks.groupby('peak')[['pos', 'neg']].mean().round(5))

    return blocks


def _matches():
    peaks = pd.read_csv(FLOWS / 'summary.csv').query('cutoff == 20').copy()
    blocks = pd.read_csv(FLOWS / 'blocks.csv')
    blocks['peak'] = blocks.closest.map(dict(zip(peaks.source, peaks.peak)))
    blocks = _block_gaps(blocks, peaks)
    assert not blocks.peak.isna().any()

    fig = plt.figure(figsize=(6.6, 4.45))
    grid = fig.add_gridspec(2, 2, left=.106, right=.986, bottom=.094, top=.929,
                            wspace=.31, hspace=.63, height_ratios=(1, .88))
    cells = [grid[0, 0], grid[0, 1], grid[1, :]]
    a, b, c = [fig.add_subplot(cell) for cell in cells]
    _frame(a, '(a)  Kurtosis and energy')
    _frame(b, '(b)  Antipodal differences')
    _frame(c, '(c)  Nearest flow in each chain')

    for peak in peaks.itertuples():
        color = COLORS[peak.peak]
        part = blocks[blocks.peak == peak.peak]
        a.scatter(100 * part.share, part['kurtosis'], color=color, s=10,
                  alpha=.56, linewidth=0)
        b.scatter(part.pos, part.neg, color=color, s=10, alpha=.56, lw=0)
        points = [(a, 100 * peak.share2, peak.kurt_mean),
                  (b, peak.pos, peak.neg)]

        for ax, x, y in points:
            ax.plot(x, y, 'D', ms=5, mfc='white', mec=color, mew=1.2)

            offset = (0, 7) if ax == a else (15, -3)
            ax.annotate(peak.peak, (x, y), xytext=offset, ha='center',
                        textcoords='offset points', color=color, weight='bold')

    a.set(xlabel='Energy in degree two', ylabel='Smoothed kurtosis',
          xlim=(75, 79.4), ylim=(9.68, 11.06))
    a.xaxis.set_major_formatter(PercentFormatter(100, 0))
    b.set(xlabel='Positive-vortex gap', ylabel='Negative-vortex gap',
          xlim=(.33, 1.25), ylim=(.89, 1.64))

    by_chain = blocks.pivot(index='chain', columns='block', values='peak')
    order = ['prolate_2', 'prolate_0', 'oblate_0', 'oblate_2',
             'prolate_1', 'prolate_3', 'oblate_3', 'oblate_1']
    labels = by_chain.loc[order].to_numpy()
    codes = np.array([[ord(s) - 65 for s in row] for row in labels])
    colors = ListedColormap([COLORS[k] for k in 'ABCD'])
    c.grid(False)
    c.imshow(codes, cmap=colors, aspect='auto', interpolation='nearest')

    for (i, j), name in np.ndenumerate(labels):
        c.text(j, i, name, ha='center', va='center', color='white',
               weight='bold', fontsize=8)

    c.set_xticks(range(10), range(1, 11))
    c.set_yticks(range(8), [s.replace('_', ' ').title() for s in order])
    c.set_xticks(np.arange(.5, 9), minor=True)
    c.set_yticks(np.arange(.5, 7), minor=True)
    c.set_axisbelow(False)
    c.grid(which='minor', color='white', lw=.8)
    c.tick_params(which='both', length=0, labelsize=8)
    c.spines[['left', 'bottom']].set_visible(False)
    c.set_xlabel('End of block (thousands of retained moves)')
    _save(fig, 'field11')


def _branch_line(ax, name, n, y):
    ax.plot(n, y, marker='o', color=COLORS[name], ms=3.4, lw=1.3,
            ls='--' if name == 'X' else '-', mec='white', mew=.45, label=name)


def _branches():
    table = pd.read_csv(BRANCHES / 'paths.csv')
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(6.6, 3.7))
    fig.subplots_adjust(left=.10, right=.96, top=.98, bottom=.13, hspace=.13)
    offsets = dict(A=(0, 8), B=(-8, 9), C=(-24, -1), D=(0, 9), X=(1, -13))

    for name, color in COLORS.items():
        rows = table[table.branch == name].sort_values('N')
        end = -1 if name == 'X' else 0
        n = rows.N.iloc[end]

        for ax, y in [(a, rows.kurt_mean), (b, 100 * rows.share2)]:
            _branch_line(ax, name, rows.N, y)
            ax.plot(n, y.iloc[end], 's' if name == 'X' else 'o', ms=5.4,
                    color=color, mec='white', mew=.6)
            if name != 'X':
                shift = dict(A=-.02, B=.02, C=-.036, D=.036)
                pos = y.iloc[-1] + (shift[name] if ax == a else 0)
                ax.text(258, pos, name, color=color, weight='bold',
                        va='center')

        a.annotate(f'{name}  {n}', (n, rows.kurt_mean.iloc[end]),
                   xytext=offsets[name], textcoords='offset points',
                   color=color, weight='bold', ha='center')

    a.set(ylabel='Smoothed kurtosis', ylim=(9.69, 11.72))
    b.set(xticks=range(96, 257, 16), xlabel=r'Matrix size $N$', xlim=(94, 263),
          ylabel='Energy in degree two', ylim=(74.8, 79.4))
    b.yaxis.set_major_formatter(PercentFormatter(100, 0))

    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(color='#e2e8eb', lw=.5)
        ax.tick_params(length=0)

    _save(fig, 'field11_branches')


def _entropy():
    table = pd.read_csv(BRANCHES / 'entropy_L20.csv')
    assert table.complete.all() and len(table) == 111
    fig = plt.figure(figsize=(6.6, 4.55))
    grid = fig.add_gridspec(2, 2, left=.10, right=.98, top=.93, bottom=.105,
                            wspace=.26, hspace=.68, height_ratios=(1.5, 1))
    cells = [grid[0, :], grid[1, 0], grid[1, 1]]
    a, b, c = [fig.add_subplot(cell) for cell in cells]
    _frame(a, '(a)  Entropy relative to the leading branch')

    for name in 'XABCD':
        rows = table[table.branch == name].sort_values('N')
        _branch_line(a, name, rows.N, rows.gap)

    for name, n in zip('XAB', [130, 199, 242]):
        a.text(n, .87, f'{name} leads', color=COLORS[name], ha='center',
               weight='bold')

    a.set(xticks=range(96, 257, 16), xlim=(94, 258), ylim=(-16, 2.7),
          xlabel=r'Matrix size $N$', ylabel=r'$N^2(S_p-\max S_p)$')
    a.legend(ncol=5, loc='lower left', frameon=False, handlelength=1.4,
             columnspacing=.9, handletextpad=.35)

    values = table.pivot(index='N', columns='branch',
                         values=['entropy', 'score'])

    for ax, old, new, lo, hi, label in [(b, 'X', 'A', 168, 176, 'b'),
                                        (c, 'A', 'B', 223, 234, 'c')]:
        _frame(ax, f'({label})  {new} minus {old}')
        ax.axhline(0, color='#80909a', lw=.8)

        for key, style, color in [('entropy', 'o-', COLORS[new]),
                                  ('score', 's--', '#516875')]:
            val = values.loc[lo:hi, key]
            delta = val[new] - val[old]
            ax.plot(delta.index, delta, style, ms=3.6, lw=1.15, color=color,
                    mfc=color if key == 'entropy' else 'white')

        ax.set(xticks=range(lo, hi + 1, 2), xlabel=r'Matrix size $N$')

    b.set_ylabel('Difference')
    _save(fig, 'field11_entropy')


def _endpoint():
    data = pd.read_csv(BRANCHES / 'gray_endpoint.csv')
    data = data.query('cutoff == 20 and N >= 180')
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.25))
    fig.subplots_adjust(left=.085, right=.98, top=.83, bottom=.215, wspace=.26)

    for i, ax in enumerate(axes):
        _frame(ax, ['(a)  Smoothed kurtosis', '(b)  Largest curvature'][i])
        ax.axvspan(185, 186, color='#e4e9ec', zorder=-1)
        ax.set(xticks=range(180, 187), xlabel=r'Matrix size $N$',
               xlim=(179.8, 186.3))
        key = ['k', 'curvature'][i]

        for label, name, style, color in [('Maximum X', 'maximum', 'o-', 'X'),
                                          ('Saddle', 'saddle', '^-', 'D')]:
            ax.plot(data.N, data[name + '_' + key], style, ms=4.5, lw=1.1,
                    color=COLORS[color], mec='white', mew=.6, label=label)

    axes[0].legend(frameon=False, loc='center left', handlelength=1.4)
    axes[1].axhline(0, color='#80909a', lw=.8)
    _save(fig, 'field11_endpoint')


def _traces():
    traces = pd.read_csv(OUTPUT / 'windows.csv')
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.6, 4.1))
    fig.subplots_adjust(left=.09, right=.96, top=.92, bottom=.115, hspace=.55)

    for ax, (n, field) in zip(axes, [(256, 2), (256, 11), (96, 15)]):
        _frame(ax, rf'Field {field}, $N={n}$')
        data = traces.query('N == @n and field == @field')

        for name, rows in data.groupby('chain'):
            label = 'Prolate' if 'prolate' in name else 'Oblate'
            color = '#694496' if label == 'Prolate' else '#087a78'
            ax.plot(rows.end, rows['kurtosis'], lw=.53, color=color,
                    alpha=.84, label=label)

        ax.set_xlim(0, 10000)

    lines, labels = axes[0].get_legend_handles_labels()
    handles = dict(zip(labels, lines))
    fig.legend(handles.values(), handles, loc='upper right', ncol=2,
               frameon=False, bbox_to_anchor=(.98, 1))
    axes[1].set_ylabel('Smoothed kurtosis')
    axes[-1].set_xlabel('Retained iteration')
    _save(fig, 'mixing')


def main():
    plt.switch_backend('Agg')
    FIGURES.mkdir(exist_ok=True)
    mpl.rcParams.update({'font.family': 'STIXGeneral', 'font.size': 9,
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .55, 'axes.edgecolor': INK,
                         'text.color': INK, 'axes.labelcolor': INK})
    _matches()
    _branches()
    _entropy()
    _endpoint()
    _traces()


if __name__ == '__main__':
    main()
