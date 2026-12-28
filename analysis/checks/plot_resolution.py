"""Rebuild Figures 3–5 from the saved spatial comparisons and forecasts.

All three figures use the full 16-field sample. For field 2 at N = 256
the forecast is the higher-kurtosis state, including in the spatial means.
"""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter


ANALYSIS = Path(__file__).resolve().parents[1]
DATA = ANALYSIS.parent / "results"
OLD = ANALYSIS / "comparison"
SIZES = (32, 48, 64, 96, 128, 256)
SERIES = ("Sample mean", "Matrix theory", "MRS")
HMC = "#245575"
MATRIX = "#ab4100"
MRS = "#34324d"
INK = "#283242"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def kurtosis(n):
    if n == 256:
        records = rows(DATA / "step8/fields.csv")
        names = ("kurtosis", "se", "matrix_theory", "standard_theory")
    else:
        records = [r for r in rows(OLD / "comparison.csv")
                   if int(r["N"]) == n and r["metric"] == "kurt_fixed64"]
        names = ("hmc_mean", "hmc_mcse", "matrix", "mrs")

    records.sort(key=lambda row: int(row["field"]))
    assert [int(r["field"]) for r in records] == list(range(1, 17))
    values = np.array([[float(r[c]) for c in names] for r in records])

    if n == 256:
        # The spatial arrays retain more digits than the field summary.
        for field, record in enumerate(values, 1):
            with np.load(DATA / f"step13/256_{field}.npz") as d:
                np.testing.assert_allclose(record[0], d["kurt"], atol=5e-5)
                record[0] = d["kurt"]

        assert values[1, 2] == 6.113

    return values.T


def spatial_means():
    names = ("maximum", "minimum", "degree_2_share", "odd_ratio")
    table = {(int(r["N"]), r["series"]): [float(r[c]) for c in names]
             for r in rows(OLD / "resolution_means.csv")}
    old = np.array([[table[n, s] for s in SERIES] for n in SIZES[:-1]])

    degree = np.arange(1, 17)
    odd = np.repeat(degree, 2 * degree + 1) % 2 == 1
    energy = {int(r["field"]): float(r["energy"])
              for r in rows(OLD / "initial_fields.csv")}
    values = np.empty((16, 3, 4))

    for i in range(16):
        with np.load(DATA / f"step13/256_{i + 1}.npz") as case:
            for j, name in enumerate(("s", "matrix", "mrs")):
                u = case["mean" if j == 0 else "w_" + name]
                ratio = np.linalg.norm(u[odd]) / np.linalg.norm(u)

                # Convert the common comparison denominator to total energy.
                share = case["share_" + name][0] * case["E"] / energy[i + 1]
                values[i, j] = (case["max_" + name], case["min_" + name],
                                share, ratio)

    means = np.concatenate([old, values.mean(0, keepdims=True)])
    assert means.shape == (6, 3, 4) and np.isfinite(means).all()
    return means


def frame(ax, title):
    ax.set_title(title, loc="left", fontsize=10, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dce0", lw=.45)
    ax.tick_params(length=2.5, width=.55, pad=3)


def size_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, labels=SIZES)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(28.6, 289)


def scatter(ax, x, matrix, mrs, limits):
    ax.plot(limits, limits, color="#6f7a83", ls=(0, (4, 3)), lw=.85)
    ax.set(xlim=limits, ylim=limits)
    ax.scatter(x, mrs, marker="s", s=19, fc="white", ec=MRS, lw=1.1,
               zorder=2)
    ax.scatter(x, matrix, s=21, fc=MATRIX, ec="white", lw=.4, zorder=3)


def save(fig, name, handles):
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               handletextpad=.5, frameon=False, columnspacing=2.4)
    target = ANALYSIS / "figures" / f"{name}.pdf"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, metadata={"CreationDate": None})
    plt.close(fig)


def resolution():
    means = spatial_means()
    print("Maximum, minimum, degree-two share and odd RMS ratio at N = 256")
    print(means[-1])

    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.9))
    fig.subplots_adjust(left=.095, right=.986, top=.935, bottom=.175,
                        wspace=.33, hspace=.43)
    panels = [
        ("Positive vortex", "Maximum vorticity", (1, 2.25),
         np.arange(1, 2.26, .25)),
        ("Negative vortex", "Minimum vorticity", (-2, -.75),
         np.arange(-2, -.74, .25)),
        ("Energy in degree two", "Share of total energy", (.83, 1),
         [.85, .9, .95, 1]),
        ("Antipodal asymmetry", "Odd RMS / total RMS", (-.012, .2),
         [0, .05, .1, .15, .2]),
    ]

    for j, ax in enumerate(axes.flat):
        heading, label, limits, ticks = panels[j]
        frame(ax, f"({chr(97 + j)})  {heading}")
        size_axis(ax)
        ax.axvspan(80, 155, fc="#eff3f6", zorder=-1)

        sample, matrix, mrs = means[:, :, j].T
        ax.plot(SIZES, sample, color=HMC, lw=1.55, marker="o", ms=4.2,
                mec="white", mew=.55, label=SERIES[0], zorder=4)
        ax.plot(SIZES, matrix, color=MATRIX, lw=1.25, ls=(0, (4, 2)),
                marker="o", ms=6.8, mfc="white", mew=1.05, label=SERIES[1],
                zorder=3)
        ax.plot(SIZES, mrs, color=MRS, lw=1.1, ls=(0, (1.5, 1.8)), marker="s",
                ms=4, mfc="white", mew=1, label=SERIES[2], zorder=2)
        ax.set(ylim=limits, yticks=ticks, ylabel=label)

        if j >= 2:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_xlabel(r"Matrix size $N$", labelpad=2)

    save(fig, "resolution", axes[0, 0].get_legend_handles_labels()[0])


def theory_markers():
    return [Line2D([], [], color=MATRIX, marker="o", ms=5, ls="",
                   label=SERIES[1]),
            Line2D([], [], color=MRS, marker="s", mfc="white", ls="",
                   ms=4.5, label=SERIES[2])]


def predictions():
    sample, se, matrix, mrs = kurtosis(256)
    print("Kurtosis means at 256", np.mean([sample, matrix, mrs], axis=1))
    print("MAEs at 256", np.abs([matrix - sample, mrs - sample]).mean(1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    fig.subplots_adjust(left=.075, right=.99, top=.9, bottom=.25, wspace=.37)

    frame(a, r"(a)  Forecasts at $N=256$")
    scatter(a, sample, matrix, mrs, (2, 11.6))
    a.set(xticks=range(2, 12, 2), yticks=range(2, 12, 2),
          xlabel="Sampled kurtosis", ylabel="Predicted kurtosis")
    a.annotate("Field 2", xy=(sample[1], matrix[1]), xytext=(-6, 4),
               ha="right", color=MATRIX, textcoords="offset points")

    frame(b, "(b)  Matrix prediction errors")
    b.axhline(0, lw=.8, color="#687485")
    index = np.arange(1, 17)
    b.errorbar(index, matrix - sample, yerr=2 * se, fmt="o", ms=3.7,
               mew=.8, color=MATRIX, elinewidth=.9, capsize=1.7)
    b.annotate(f"Field 2   +{matrix[1] - sample[1]:.3f}",
               xy=(2, matrix[1] - sample[1]), xytext=(8, -3),
               color=MATRIX, textcoords="offset points")
    b.set(xlim=(.3, 16.7), ylim=(-.075, .38), xticks=index,
          yticks=[-.05, 0, .05, .10, .15, .20, .25, .30, .35],
          xlabel="Initial field", ylabel="Predicted minus sampled")
    b.tick_params(axis="x", labelsize=7.7)
    save(fig, "predictions", theory_markers())


def sizes():
    data = rows(OLD / "size_series.csv")
    sample = {int(r["N"]): float(r["hmc_mean"]) for r in data
              if int(r["N"]) < 96 and r["metric"] == "kurt_fixed64"}
    forecast = {n: kurtosis(n) for n in SIZES[3:]}
    sample.update({n: values[0].mean() for n, values in forecast.items()})

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    fig.subplots_adjust(left=.074, right=.99, top=.9, bottom=.25, wspace=.35)
    frame(a, "(a)  Mean over 16 fields")
    size_axis(a)
    line, = a.plot(SIZES, [sample[n] for n in SIZES], lw=1.2, marker="o",
                   ms=4, color=HMC, label=SERIES[0])

    for n, (_, _, matrix, mrs) in forecast.items():
        a.scatter(n, mrs.mean(), marker="s", s=23, fc="white", ec=MRS,
                  lw=1.15, zorder=3)
        a.scatter(n, matrix.mean(), s=64, fc="none", ec=MATRIX, lw=1.1,
                  zorder=4)

    a.set(ylim=(4.34, 7.84), ylabel="Smoothed kurtosis",
          xlabel=r"Matrix size $N$")

    delta, _, matrix, mrs = forecast[128] - forecast[96]
    frame(b, r"(b)  Change from $N=96$ to $128$")
    scatter(b, delta, matrix, mrs, (-.88, .99))
    b.set(xlabel="Change in sampled kurtosis",
          ylabel="Change in predicted kurtosis")

    for field, offset in [(4, (-9, -3)), (11, (4, 2)), (15, (3, 3))]:
        i = field - 1
        b.annotate(str(field), xy=(delta[i], matrix[i]), xytext=offset,
                   color=MATRIX, textcoords="offset points", fontsize=8.5)

    print("Change MAEs", np.abs([matrix - delta, mrs - delta]).mean(1))
    print("Agreement in sign", sum(matrix * delta > 0), sum(mrs * delta > 0))
    save(fig, "sizes", [line, *theory_markers()])


if __name__ == "__main__":
    plt.switch_backend("Agg")
    mpl.rcParams.update({"font.family": "STIXGeneral", "font.size": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .55, "axes.edgecolor": INK,
                         "text.color": INK, "axes.labelcolor": INK})
    resolution()
    predictions()
    sizes()
