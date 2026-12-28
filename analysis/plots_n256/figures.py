"""Redraw the seven comparison figures using only NumPy and Matplotlib."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
DATA = dict(np.load(HERE / 'plot_data.npz'))
N = DATA['sizes']
BLUE, ORANGE, PLUM = '#205879', '#b34708', '#403853'
INK, GRAY, GRID = '#192f41', '#4a6070', '#dce4ea'
PALE = '#d5e8f1'
FIGSIZE = (10.4, 6.45)
HEADING = dict(fontsize=14, color=INK, weight='bold')
STYLES = [
    dict(marker='o', color=BLUE, lw=1.8, ms=5.9, mec='white', mew=.7,
         label='Sample mean', zorder=4),
    dict(marker='o', color=ORANGE, lw=1.55, ms=9.5, mew=1.6, mfc='white',
         ls=(0, (4, 2.5)), label='Matrix theory', zorder=3),
    dict(marker='s', color=PLUM, lw=1.55, ms=6, mew=1.5, mfc='white',
         ls=(0, (1.3, 2)), label='MRS', zorder=2)
]

mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 12.5, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.edgecolor': GRAY, 'axes.linewidth': .75,
    'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .7,
    'ytick.major.width': .7, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True,
    'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white'
})


def canvas(title, subtitle):
    fig = plt.figure(figsize=FIGSIZE)
    fig.text(.048, .933, title, weight='bold', fontsize=21)
    fig.text(.049, .885, subtitle, color=GRAY, fontsize=13)
    return fig


def legend(fig, handles=None, pos=.821):
    if handles is None:
        handles = [Line2D([], [], **s) for s in STYLES]

    fig.legend(handles=handles, ncol=len(handles), loc='center',
               bbox_to_anchor=(.505, pos), columnspacing=2.3,
               handlelength=2.3, handletextpad=.55, fontsize=12.5)


def panel(ax, title):
    ax.set_title(title, loc='left', pad=9, **HEADING)
    ax.grid(axis='y', color=GRID, lw=.75)
    ax.tick_params(length=3, pad=5)


def note(fig, text):
    fig.text(.049, .034, text, color=GRAY, fontsize=11.5)


def sizes(ax, ticks=N):
    ax.set_xscale('log', base=2)
    ax.set_xlim(29, ticks[-1] * 1.09)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ticks, labels=[str(k) for k in ticks])


def curves(ax, x, v, styles=STYLES):
    for series, style in zip(v.T, styles):
        ax.plot(x, series, **style)

    sizes(ax, x)


def values():
    fig = canvas('Large-scale flow across six matrix sizes',
                 'Means over all 16 vortex fields. The extrema are measured '
                 'in each sampled state before averaging.')
    legend(fig)
    means = DATA['values'].mean(1)
    panels = [
        ('(a)  Strongest positive vortex', (1.03, 2.27), [1.1, 1.4, 1.7, 2]),
        ('(b)  Strongest negative vortex', (-1.88, -.74),
         [-1.8, -1.5, -1.2, -.9]),
        ('(c)  Energy in degree two', (83.9, 99.8), [85, 90, 95]),
        ('(d)  Antipodal asymmetry', (-1.6, 20.3), [0, 5, 10, 15, 20])
    ]

    for i, (head, limits, ticks) in enumerate(panels):
        ax = fig.add_axes([.105 + .466 * (i % 2), .51 - .33 * (i // 2),
                           .386, .206])
        panel(ax, head)
        curves(ax, N, means[:, :, i] * (100 if i >= 2 else 1))
        ax.set(ylim=limits, yticks=ticks)

        if i >= 2:
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.set_xlabel(r'Matrix size $N$', labelpad=4)

    note(fig, 'Panels (a), (b) and (d) use smoothed vorticity. '
         'Panel (d) measures the relative RMS amplitude of the odd harmonics.')
    return fig


def patterns():
    fig = canvas('How closely do the theories reproduce the flow?',
                 'Relative RMS error against the aligned sample mean. '
                 'A smaller value indicates a closer match.')
    legend(fig, [Line2D([], [], **s) for s in STYLES[1:]])
    ax = fig.add_axes([.102, .215, .356, .50])
    panel(ax, '(a)  Mean over 15 fields')
    err = DATA['errors'][:, :, :, 3] * 100
    use = np.arange(16) != 1
    mean = err[:, use].mean(1)
    curves(ax, N, mean, STYLES[1:])
    ax.set(ylim=(-.8, 35), yticks=[0, 10, 20, 30])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel(r'Matrix size $N$', labelpad=6)

    for y, color in zip(mean[-1], (ORANGE, PLUM)):
        ax.annotate(f'{y:.2f}%', (256, y), xytext=(-3, 11),
                    textcoords='offset points', ha='right', color=color,
                    weight='bold')

    ax = fig.add_axes([.555, .174, .407, .55])
    panel(ax, r'(b)  Individual fields at $N=256$')
    x, y = err[-1].T
    fields = np.arange(1, 17)
    ax.grid(False)
    ax.grid(axis='x', color=GRID, lw=.7)
    ax.axhspan(1.5, 2.5, color='#f8eadd')
    ax.hlines(fields, x, y, lw=1.25, color='#9aabba')
    ax.plot(x, fields, 'o', color=ORANGE, mfc='white', mew=1.45, ms=6)
    ax.plot(y, fields, 's', color=PLUM, mfc='white', mew=1.3, ms=5)
    ax.set(xlim=(-.8, 50), ylim=(16.65, .35), yticks=fields)
    ax.set_xticks(np.arange(0, 51, 10))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(axis='y', labelsize=10.4, length=0, pad=7)
    ax.set_ylabel('Vortex field')
    ax.set_xlabel('Whole-flow error')
    ax.text(48.5, 2, 'Field 2', ha='right', va='center', color=ORANGE,
            fontsize=11, weight='bold')

    note(fig, 'Panel (a) excludes field 2 at every size as planned. '
         'Including it gives 2.68% for matrix theory and 29.79% for MRS at '
         r'$N=256$.')
    return fig


def kurtosis():
    fig = canvas('Kurtosis for vortex and smooth initial fields',
                 'Each series averages the same 16 fields within its family. '
                 'The vertical scales differ between panels.')
    legend(fig)
    for i, (label, key, ticks) in enumerate([
            ('(a)  Random vortices', 'kurtosis', [3, 4, 5, 6, 7, 8]),
            ('(b)  Smooth random fields', 'smooth', [2, 2.2, 2.4, 2.6, 2.8])
    ]):
        ax = fig.add_axes([.104 + .466 * i, .205, .388, .506])
        panel(ax, label)
        series = DATA[key]
        curves(ax, N[:len(series)], series)
        margin = (ticks[-1] - ticks[0]) * .06
        ax.set(yticks=ticks, ylim=(ticks[0] - margin, ticks[-1] + margin))
        ax.set_xlabel(r'Matrix size $N$', labelpad=6)
        ax.set_ylabel('Mean vorticity kurtosis', labelpad=5)

    note(fig, 'The vortex series extends to 256. Smooth-field runs end at '
         r'128. All curves use the same smoothing time, $1/64$.')
    return fig


def field15():
    fig = canvas('Field 15 shifts toward the higher-kurtosis state',
                 'Eight chains per size, with 23,000 retained moves each. '
                 'The two matrix predictions come closer together as N grows.')
    axes = [.116, .206, .37, .5]
    ax = fig.add_axes(axes)
    panel(ax, '(a)  Sampled kurtosis distributions')
    levels = DATA['occ_sizes']
    density = DATA['density']
    edges = DATA['edges']
    pairs = DATA['occ_pairs']
    prob = 1 / (1 + np.exp(-DATA['occ_logodds']))
    chains = DATA['occ_chains']
    share = chains.mean(1)
    se = chains.std(1, ddof=1) / np.sqrt(chains.shape[1])
    ax.grid(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set(ylim=(-.12, 4.1), xlim=(6.82, 8.55), yticks=np.arange(4) + .33)
    ax.set_yticklabels([f'$N={n}$' for n in levels[::-1]])
    ax.set_xticks([7, 7.5, 8, 8.5])
    ax.set_xlabel('Smoothed vorticity kurtosis', labelpad=6)

    for i, y in enumerate(density):
        base = 3 - i
        ax.stairs(base + y * .86 / density.max(), edges, baseline=base,
                  color=BLUE, lw=1.0, facecolor=PALE, fill=True,
                  edgecolor=BLUE)
        ax.plot(pairs[i], [base - .01] * 2, 'o', color=ORANGE, mfc='white',
                ms=7.8, mew=1.55, zorder=4)

    leg = [Patch(fc=PALE, ec=BLUE, label='Sample density'),
           Line2D([], [], marker='o', ls='', mec=ORANGE, mfc='white',
                  mew=1.5, ms=8, label='Matrix peaks')]
    ax.legend(handles=leg, ncol=2, loc='center', bbox_to_anchor=(.45, 1.23),
              columnspacing=1.3, handlelength=1.5, handletextpad=.5)

    ax = fig.add_axes([.585, .206, .37, .5])
    panel(ax, '(b)  Time in the higher state')
    ax.axhline(50, color='#72828f', ls=(0, (3, 3)), lw=1.0)
    ax.plot(levels, 100 * prob, **STYLES[1])
    ax.errorbar(levels, 100 * share, 100 * se, capsize=4, ecolor=BLUE,
                elinewidth=1.25, capthick=1.25, **STYLES[0])
    ax.set(ylim=(-4, 104), xlim=(85, 115), xticks=levels,
           yticks=[0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel(r'Matrix size $N$', labelpad=6)
    ax.legend(loc='center', ncol=2, bbox_to_anchor=(.46, 1.23),
              columnspacing=1.4, handletextpad=.5, handlelength=2.1)

    for x, y, offset in zip(levels, share, [(0, 16), (-12, 17),
                                           (-17, 16), (0, 16)]):
        ax.annotate(f'{y:.1%}', (x, 100 * y), xytext=offset,
                    textcoords='offset points', color=BLUE, ha='center',
                    weight='bold', fontsize=12)

    note(fig, 'Shares use 50-move windows. Bars show one standard error '
         'across chains. The split at 96 motivated the other three tests.')
    return fig


def rasters():
    # The latitude factors incorporate the rotation and heat smoothing.
    d = DATA['latitude']
    height = d.shape[2]
    y = (np.arange(height) + .5) * 2 / height - 1
    x = (np.arange(2 * height) + .5) * 2 / height - 2
    phi = x[None, :] * np.pi / 2 / np.sqrt(1 - y[:, None] ** 2)
    images = np.zeros((d.shape[1], height, 2 * height))

    for m in range(17):
        images += d[16 + m, :, :, None] * np.cos(m * phi)

        if m:
            images += d[16 - m, :, :, None] * np.sin(m * phi)

    return images


def globe(fig, rect, image, scale):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set(xlim=(-2.02, 2.02), ylim=(-1.02, 1.02))
    obj = ax.imshow(image, origin='lower', extent=(-2, 2, -1, 1),
                    cmap=scale.cmap, norm=scale.norm, interpolation='bilinear')
    oval = Ellipse((0, 0), 4, 2, fill=False, color=GRAY, lw=.65, zorder=4)
    ax.add_patch(oval)
    obj.set_clip_path(oval)
    v = np.linspace(-np.pi / 2, np.pi / 2, 200)
    line = dict(color='#243c51', lw=.48, alpha=.22)

    for meridian in np.arange(-120, 121, 60):
        ax.plot(meridian / 90 * np.cos(v), np.sin(v), **line)

    for lat in np.deg2rad([-60, -30, 0, 30, 60]):
        u = np.interp(np.pi * np.sin(lat), 2 * v + np.sin(2 * v), v)
        edge = 2 * np.cos(u)
        ax.plot([-edge, edge], [np.sin(u)] * 2, **line)


def color_scale(fig, images, y):
    limit = np.ceil(np.max(np.abs(images)) * 2) / 2
    norm = mpl.colors.Normalize(-limit, limit)
    cmap = mpl.colormaps['RdBu_r'].resampled(1025)
    scale = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([.403, y, .357, .017])
    tick = int(limit)
    bar = fig.colorbar(scale, cax=cax, orientation='horizontal',
                       ticks=np.arange(-tick, tick + 1))
    bar.outline.set_linewidth(.5)
    bar.ax.tick_params(labelsize=10.5, width=.55, length=2.5, pad=3)
    fig.text(.384, y + .008, 'Smoothed vorticity', ha='right', va='center',
             fontsize=12)
    return scale


def asymmetry(images):
    fig = canvas(r'Antipodal asymmetry at $N=256$',
                 'Each percentage gives the relative RMS amplitude of '
                 'odd harmonics. At zero, opposite points agree.')
    scale = color_scale(fig, images, .102)
    labels = ['Aligned sample mean', 'Matrix theory', 'MRS']
    centers = [.246, .532, .818]

    for x, name, color in zip(centers, labels, (BLUE, ORANGE, PLUM)):
        fig.text(x, .812, name, color=color, ha='center', weight='bold',
                 fontsize=15)

    for row, field in enumerate([15, 11]):
        y = .531 - row * .32
        fig.text(.076, y + .12, f'Field {field}', ha='center', va='center',
                 rotation=90, **HEADING)

        for k, x in enumerate(centers):
            globe(fig, [x - .138, y, .276, .247], images[row * 3 + k], scale)
            fraction = DATA['values'][-1, field - 1, k, 3]
            fig.text(x, y - .021, f'{fraction:.1%}', color=INK,
                     ha='center', fontsize=13.5)

    note(fig, 'All maps in a row share the sample’s orientation. '
         'At this size the chains for field 15 disagree about state '
         'occupation.')
    return fig


def field2(images):
    fig = canvas(r'Field 2 at $N=256$ has two competing matrix predictions',
                 'Both chains remained near the lower-kurtosis pattern. '
                 'The percentages give whole-flow errors against the sample.')
    scale = color_scale(fig, images, .508)
    labels = ['Sample mean', 'Matrix, lower state', 'Matrix, higher state',
              'MRS']
    colors = [BLUE, ORANGE, ORANGE, PLUM]
    fit = ['Reference'] + [f'{q:.2%}' for q in DATA['field2_fit']]

    for j, (name, color) in enumerate(zip(labels, colors)):
        x = .147 + j * .235
        fig.text(x, .804, name, color=color, ha='center', weight='bold',
                 fontsize=13.3)
        globe(fig, [x - .113, .592, .226, .197], images[j], scale)
        fig.text(x, .563, fit[j], ha='center')

    ax = fig.add_axes([.103, .156, .615, .237])
    panel(ax, 'Kurtosis in consecutive 50-move windows')
    ax.grid(False)
    x = np.arange(25, 3000, 50)
    lines = []

    starts = ['Oblate start', 'Prolate start']
    styles = ['-', (0, (4, 2))]

    for values, color, label, style in zip(DATA['traces'], [BLUE, '#158179'],
                                           starts, styles):
        line, = ax.plot(x, values, color=color, lw=1.42, ls=style, label=label)
        lines.append(line)

    fig.legend(handles=lines, loc='center right', bbox_to_anchor=(.984, .423),
               ncol=2, fontsize=11.5, handletextpad=.55, columnspacing=1.25)
    ax.set(xlim=(0, 3000), ylim=(5.62, 6.177), yticks=[5.7, 5.9, 6.1])
    ax.set_ylabel('Kurtosis')
    ax.set_xlabel('Retained moves per chain')
    refs = [(6.113, 'Higher state', ORANGE), (5.944, 'Threshold', GRAY),
            (5.776, 'Lower state', ORANGE)]

    for value, label, color in refs:
        style = (0, (2, 3)) if color == GRAY else (0, (6, 3))
        ax.axhline(value, lw=1.2, ls=style, c=color, zorder=1)
        ax.text(1.023, value, f'{label}   {value:.3f}', va='center',
                transform=ax.get_yaxis_transform(), color=color,
                fontsize=12.5)

    note(fig, 'The forecast assigns 80.6% to the higher state. No '
         'window crossed the threshold, so equilibrium weights remain open.')
    return fig


def field_history():
    fig = canvas('Field 15 across five resolutions',
                 'At 96 the samples split into two states. At 256 the '
                 'chains disagree, so the pooled mean is provisional.')
    ax = fig.add_axes([.1, .183, .858, .551])
    ns = DATA['history_sizes']
    edges = DATA['history_bins']
    hist = DATA['history_hist']
    peaks = DATA['history_peaks']
    summary = DATA['history_stats']
    ax.set(xticks=np.arange(5), xticklabels=ns, ylim=(4.16, 8.65),
           yticks=np.arange(4.5, 8.6, .5), xlim=(-.45, 4.82))
    ax.set_xlabel(r'Matrix size $N$', labelpad=5)
    ax.set_ylabel('Smoothed vorticity kurtosis')
    ax.tick_params(length=3, pad=4)
    ax.grid(axis='y', color=GRID, linewidth=.75)
    ax.axvspan(3.59, 4.82, zorder=0, color='#f2f5f7')

    for i, counts in enumerate(hist):
        density = counts / counts.sum() / np.diff(edges)
        a, b = np.flatnonzero(counts)[[0, -1]]
        base = i + .06
        ax.stairs(base + .117 * density[a:b + 1], edges[a:b + 2],
                  orientation='horizontal', baseline=base, fill=True,
                  edgecolor=BLUE, facecolor=PALE, lw=.85)
        first = ax.scatter([i - .18] * 2, peaks[i, :2], s=61, color=ORANGE,
                           zorder=3, ec='white', lw=.6)
        second = ax.scatter(i - .18, peaks[i, 2], marker='s', s=53,
                            fc='white', ec=PLUM, lw=1.55, zorder=3)

        for avg, sd in summary[i]:
            if np.isfinite(avg):
                obs = ax.errorbar(i - .05, avg, yerr=sd, color=BLUE,
                                  fmt='D', ms=5.3, capsize=3, elinewidth=1.4)

    ax.text(4.18, 6.29, 'Starts disagree', color=GRAY, ha='center',
            fontsize=12.5, style='italic')
    fig.legend([first, second, obs, Patch(fc=PALE, ec=BLUE)],
               ['Matrix peaks', 'MRS peak', 'Sample mean ± SD',
                'Sample density'], loc='center', bbox_to_anchor=(.50, .815),
               ncol=4, columnspacing=1.6, handletextpad=.5)
    note(fig, 'Two chains per size at 48 and 64, eight at 96, 128 and 256. '
         'At 96, a 50-move mean above 7.75 defines the upper state.')
    return fig


def main():
    images = rasters()
    names = ['resolution', 'flow-errors', 'antipodes', 'kurtosis',
             'field-15', 'field-2', 'field-15-history']
    figures = [values, patterns, lambda: asymmetry(images[:6]), kurtosis,
               field15, lambda: field2(images[6:]), field_history]
    meta = {'Title': 'Equilibrium predictions through N = 256',
            'CreationDate': None}

    with PdfPages(HERE / 'zeitlin-comparison.pdf', metadata=meta) as pdf:
        for name, make in zip(names, figures):
            fig = make()
            fig.savefig(HERE / f'{name}.png', dpi=200)
            pdf.savefig(fig, dpi=320)
            plt.close(fig)


if __name__ == '__main__':
    main()

