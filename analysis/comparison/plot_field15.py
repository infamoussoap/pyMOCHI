"""Reproduce Figure 6 from the saved chains or the compact analysis tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from plot_comparison import HMC, INK, MATRIX, MRS

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parents[1] / "results"
CHAINS = {96: ("step6", range(5, 9)), 128: ("step7", range(4))}
SIZES = [48, 64, 96, 128]
EDGES = np.arange(130, 221) / 25


def _samples(n):
    directory, runs = CHAINS[n]
    draws = []

    for pattern in ("l2oblate", "l2prolate"):
        for index in runs:
            name = f"B_N{n}_seed15_{pattern}_{index}.npz"
            with np.load(RESULTS / directory / name) as data:
                chain = data["kurt_fixed64"]

            if chain.shape != (28000,):
                raise ValueError(f"Unexpected chain length in {name}")

            draws.append(chain[5000:])

    return np.concatenate(draws)


def _maxima(n):
    values = {"matrix": [], "mrs": []}
    with (RESULTS / "step6" / "theory" / "states.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["N"]) != n or row["field"] != "15":
                continue

            if int(row["rising_directions"]) == 0:
                values[row["model"]].append(float(row["kurt_mean"]))

    return values


def _draws(n):
    if n >= 96:
        return _samples(n).reshape(8, 23000)

    folder = RESULTS / "step3"
    paths = [folder / f"B_N{n}_seed15_eq{k}.csv" for k in (0, 1)]
    x = [np.genfromtxt(p, names=True, delimiter=",")["kurt_fixed64"]
         for p in paths]
    assert np.shape(x) == (2, 3000)
    return np.stack(x)


def _summaries(n, draws):
    if n != 96:
        return [("all", draws.ravel())]

    # Use the step 6 occupancy rule on full windows within each chain.
    # The plotted values are individual moves, not the running averages.
    smooth = np.array([np.convolve(x, np.ones(50) / 50, "valid")
                       for x in draws])
    high = smooth > 7.75
    raw = draws[:, 25:-24]
    assert high.shape == raw.shape
    assert round(high.mean(), 3) == 0.358
    return [("low", raw[~high]), ("high", raw[high])]


def _write_tables():
    with (PAPER / "field15_series.csv").open() as stream:
        rows = {int(r["N"]): r for r in csv.DictReader(stream)
                if r["N"] != "96" or r["step"] == "6"}

    records, bins = [], []

    for n in SIZES:
        row = rows[n]
        draws = _draws(n)
        np.testing.assert_allclose(draws.mean(), float(row["hmc_mean"]),
                                   rtol=0, atol=1e-9)

        maxima = _maxima(n)
        mrs = float(row["mrs"])
        refs = [float(row["matrix"])]
        if n == 96:
            refs.append(float(row["matrix_secondary"]))

        np.testing.assert_allclose(sorted(maxima["matrix"]), refs, rtol=0,
                                   atol=0.00006)
        np.testing.assert_allclose(maxima["mrs"], [mrs], rtol=0, atol=0.00006)
        secondary = refs[1] if n == 96 else None

        for label, x in _summaries(n, draws):
            records.append([n, len(draws), label, x.size, x.mean(),
                            x.std(ddof=1), refs[0], secondary, mrs])

        # Keep the pooled histogram independent of the state classification.
        counts, _ = np.histogram(draws, bins=EDGES)
        assert counts.sum() == draws.size
        bins.extend(zip([n] * len(counts), EDGES[:-1], EDGES[1:], counts))

    with (PAPER / "field15_states.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["N", "chains", "group", "moves", "sample_mean",
                         "sample_sd", "matrix_1", "matrix_2", "mrs"])
        writer.writerows(records)

    with (PAPER / "field15_histograms.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["N", "left", "right", "count"])
        writer.writerows(bins)


def _read_tables():
    with (PAPER / "field15_states.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    bins = np.loadtxt(PAPER / "field15_histograms.csv", delimiter=",",
                      skiprows=1)
    results = []

    for n in SIZES:
        group = [row for row in rows if int(row["N"]) == n]
        labels = ["low", "high"] if n == 96 else ["all"]
        assert [row["group"] for row in group] == labels
        samples = [(float(r["sample_mean"]), float(r["sample_sd"]))
                   for r in group]
        matrix = [float(group[0]["matrix_1"])]
        if n == 96:
            matrix.append(float(group[0]["matrix_2"]))

        left, right, counts = bins[bins[:, 0] == n, 1:].T
        np.testing.assert_array_equal(left, EDGES[:-1])
        np.testing.assert_array_equal(right, EDGES[1:])
        assert counts.sum() == (6000 if n < 96 else 184000)
        density = counts / (counts.sum() * (right - left))
        results.append((matrix, float(group[0]["mrs"]), samples, density))

    return results


def _plot(data):
    plt.switch_backend("Agg")
    mpl.rcParams.update({"font.family": "STIXGeneral", "font.size": 11,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.65, "axes.edgecolor": INK,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    fig.subplots_adjust(left=0.091, right=0.981, bottom=0.228, top=0.815)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dce0", linewidth=0.5)

    for n, (matrix, mrs, samples, density) in zip(SIZES, data):
        first, last = np.flatnonzero(density)[[0, -1]]
        edges = EDGES[first:last + 2]
        ax.stairs(3.2 * density[first:last + 1], edges, baseline=0,
                  orientation="horizontal",
                  transform=mpl.transforms.Affine2D().translate(n + 3.1, 0)
                  + ax.transData, fill=True, fc="#b7d9e9", ec="#4582a5",
                  lw=0.65, zorder=2)
        dots = ax.scatter([n - 1.9] * len(matrix), matrix, s=38, color=MATRIX,
                          zorder=4, linewidth=0.6, edgecolor="white")
        square = ax.scatter(n - 1.9, mrs, s=35, marker="s", facecolor="white",
                            edgecolor=MRS, linewidth=1.3, zorder=4)

        for mean, sd in samples:
            obs = ax.errorbar(n + 1.1, mean, yerr=sd, color=HMC, fmt="D",
                              ms=4.5, elinewidth=1.15, capsize=2.5, zorder=4)

    ax.set(xlim=(40, 144), ylim=(4.15, 8.68), yticks=[4.5, 5, 5.5, 6, 6.5,
                                                      7, 7.5, 8, 8.5],
           xticks=SIZES, ylabel=r"Smoothed vorticity kurtosis $\kappa_{1/64}$")
    ax.tick_params(length=3, width=0.6, pad=4)
    ax.set_xlabel(r"Matrix size $N$", labelpad=3)
    fig.text(0.09, 0.929, "Field 15", fontsize=14, weight="bold")
    fig.legend([dots, square, obs, mpl.patches.Patch(fc="#b7d9e9",
                                                    ec="#4582a5", lw=0.65)],
               ["Matrix maxima", "MRS maximum", "Sample mean ± SD",
                "Sample density"], ncol=4, loc="upper right",
               bbox_to_anchor=(0.991, 0.99), columnspacing=1.1, frameon=False,
               handlelength=1.4, handletextpad=0.45, fontsize=10.5)
    fig.text(0.09, 0.055, r"Two chains at $N=48,64$ and eight at "
             r"$N=96,128$. At $N=96$ a 50-move mean above 7.75 "
             r"defines the upper state.", fontsize=10, color="#384e61")
    target = PAPER / "figures" / "field15.pdf"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-tables", action="store_true",
                        help="Use the compact tables without the raw chains.")
    args = parser.parse_args()

    if not args.from_tables:
        _write_tables()

    _plot(_read_tables())


if __name__ == "__main__":
    main()
