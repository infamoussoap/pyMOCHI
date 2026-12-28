"""Draw the field-by-field test and the resolution comparison."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
MATRIX = "#ab4100"
MRS = "#34324d"
HMC = "#245575"
INK = "#283242"


def _rows(filename):
    with (HERE / filename).open() as stream:
        return list(csv.DictReader(stream))


def _forecast(n):
    rows = [r for r in _rows("comparison.csv")
            if int(r["N"]) == n and r["metric"] == "kurt_fixed64"]
    rows.sort(key=lambda r: int(r["field"]))

    assert [int(r["field"]) for r in rows] == list(range(1, 17))
    cols = ["hmc_mean", "hmc_mcse", "matrix", "mrs"]
    return np.array([[float(r[c]) for c in cols] for r in rows]).T


def _frame(ax, title):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dce0", linewidth=0.45)
    ax.tick_params(length=2.5, width=0.55, pad=3)
    ax.set_title(title, loc="left", pad=7, fontsize=10)


def _identity(ax, limits):
    ax.plot(limits, limits, color="#6f7a83", ls=(0, (4, 3)), lw=0.85,
            zorder=1)
    ax.set_xlim(limits)
    ax.set_ylim(limits)


def _pair(ax, x, matrix, mrs):
    ax.scatter(x, mrs, marker="s", s=19, fc="white", ec=MRS, lw=1.1, zorder=2)
    ax.scatter(x, matrix, marker="o", s=21, fc=MATRIX, ec="white", lw=0.4,
               zorder=3)


def _export(fig, name, sample=False):
    handles = [Line2D([], [], color=MATRIX, marker="o", ms=5,
                      ls="", label="Matrix theory"),
               Line2D([], [], color=MRS, marker="s", mfc="white",
                      ls="", ms=4.5, label="MRS")]
    if sample:
        handles.insert(0, Line2D([], [], color=HMC, marker="o", ms=4,
                                 lw=1.4, label="Sample mean"))

    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, borderaxespad=0, handletextpad=0.35)
    target = HERE / "figures" / name
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, metadata={"CreationDate": None})
    plt.close(fig)


def _predictions():
    k, se, matrix, mrs = _forecast(128)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.244,
                        wspace=0.34)

    _frame(left, r"(a)  Forecasts at $N=128$")
    _identity(left, (2, 11.6))
    _pair(left, k, matrix, mrs)
    left.set(xticks=range(2, 12, 2), yticks=range(2, 12, 2),
             xlabel="Sampled kurtosis", ylabel="Predicted kurtosis")

    _frame(right, r"(b)  Matrix prediction errors")
    right.axhline(0, lw=0.8, color="#687485")
    index = np.arange(1, 17)
    right.errorbar(index, matrix - k, yerr=2 * se, fmt="o", ms=3.7, mew=0.8,
                   color=MATRIX, elinewidth=0.9, capsize=1.7)
    right.set(xlim=(0.3, 16.7), ylim=(-0.09, 0.2), xticks=index,
              yticks=[-0.05, 0, 0.05, 0.10, 0.15, 0.20],
              xlabel="Initial field", ylabel="Predicted minus sampled")
    right.tick_params(axis="x", labelsize=7.7)
    _export(fig, "predictions.pdf")


def _sizes():
    data = _rows("size_series.csv")
    rows = [r for r in data if r["metric"] == "kurt_fixed64"
            and (int(r["N"]) != 96 or r["step"] != "3")]
    rows.sort(key=lambda r: int(r["N"]))
    sizes = [int(r["N"]) for r in rows]
    assert sizes == [32, 48, 64, 96, 128]

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.05))
    fig.subplots_adjust(left=0.074, right=0.99, top=0.9, bottom=0.244,
                        wspace=0.35)
    _frame(left, "(a)  Mean over 16 fields")
    left.plot(sizes, [float(r["hmc_mean"]) for r in rows], lw=1.2,
              marker="o", ms=4, color=HMC)

    for n in (96, 128):
        _, _, matrix, mrs = _forecast(n)
        left.scatter(n, np.mean(mrs), marker="s", s=23, fc="white",
                     ec=MRS, lw=1.15, zorder=3)
        left.scatter(n, np.mean(matrix), marker="o", s=64, fc="none",
                     ec=MATRIX, lw=1.1, zorder=4)

    left.set(xticks=sizes, xlim=(26, 135), ylim=(4.34, 7.74),
             ylabel="Smoothed kurtosis", xlabel=r"Matrix size $N$")

    delta, _, matrix, mrs = _forecast(128) - _forecast(96)
    _frame(right, r"(b)  Change from $96$ to $128$")
    _identity(right, (-0.88, 0.99))
    _pair(right, delta, matrix, mrs)
    right.set(xlabel="Change in sampled kurtosis",
              ylabel="Change in predicted kurtosis")
    for field, offset in [(4, (-9, -3)), (11, (4, 2)), (15, (3, 3))]:
        i = field - 1
        right.annotate(str(field), xy=(delta[i], matrix[i]), xytext=offset,
                       color=MATRIX, textcoords="offset points", fontsize=8.5)

    print("Change MAEs", np.abs(matrix - delta).mean(),
          np.abs(mrs - delta).mean())
    print("Agreement in sign", sum(matrix * delta > 0), sum(mrs * delta > 0))
    _export(fig, "sizes.pdf", sample=True)


def main():
    plt.switch_backend("Agg")
    mpl.rcParams.update({"font.family": "STIXGeneral", "font.size": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.55, "axes.edgecolor": INK,
                         "text.color": INK, "axes.labelcolor": INK})
    _predictions()
    _sizes()


if __name__ == "__main__":
    main()
