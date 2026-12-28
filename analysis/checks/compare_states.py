"""Rebuild Figures 8 and 9 from saved chains and Table 8 inputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results"
CHECKS = ROOT / "analysis" / "checks"
INK = "#24374a"
LOW = "#467da4"
HIGH = "#df842b"
THEORY = "#ab4100"
TEAL = "#007870"
GRID = "#dbe2e7"


def load_traces(folder, pattern, skip):
    paths = sorted((DATA / folder).glob(pattern))
    assert len(paths) == 8
    return np.stack([np.load(p)["kurt_fixed64"][skip:] for p in paths])


def rolling_mean(raw):
    kernel = np.ones(50) / 50
    return np.stack([np.convolve(k, kernel, "valid") for k in raw])


def summarize(raw, cut, margin):
    means = rolling_mean(raw)
    mask = means > cut
    shares = mask.mean(axis=1)
    se = shares.std(ddof=1) / np.sqrt(len(shares))

    sides = np.where(means > cut + margin, 1,
                     np.where(means < cut - margin, -1, 0))
    changes = [np.count_nonzero(np.diff(v[v != 0])) for v in sides]
    center = raw[:, 25:25 + means.shape[1]]

    return (shares.mean(), se, center[~mask].mean(), center[mask].mean(),
            sum(changes)), mask


def field_15():
    odds = {88: -3.418, 96: -1.14, 104: .373, 112: 1.358}
    rows = []

    with np.load(CHECKS / "kurtosis.npz") as original:
        for n, delta in odds.items():
            ref = json.loads((CHECKS / f"field15_N{n}.json").read_text())
            stats, _ = summarize(original[str(n)], ref["cut"], .15)
            np.testing.assert_allclose(stats[:2], [ref["share"], ref["se"]])
            assert stats[-1] == ref["switches"]
            rows.append((15, n, "original", 1 / (1 + np.exp(-delta)), *stats))

    raw = load_traces("step15/plain96", "B_N96_seed15_*.npz", 5000)
    stats, _ = summarize(raw, 7.75, .15)
    rows.append((15, 96, "repeat", rows[1][3], *stats))
    return rows


def field_2():
    theory = json.loads((DATA / "step14/theory_n224.json").read_text())
    low, high = theory["low"], theory["high"]
    cut = (high["kurt_mean"] + low["kurt_mean"]) / 2
    margin = min(.15, (high["kurt_mean"] - low["kurt_mean"]) / 4)
    prediction = 1 / (1 + np.exp(low["odds"] - high["odds"]))

    paths = [DATA / f"step14/B_N224_seed2_{s}_{i}.npz"
             for s, start in (("low", 0), ("high", 4))
             for i in range(start, start + 4)]
    raw = np.stack([np.load(p)["kurt_fixed64"][5000:] for p in paths])
    stats, mask = summarize(raw, cut, margin)

    groups = mask.mean(axis=1).reshape(2, 4)
    se = np.linalg.norm(groups.std(axis=1, ddof=1)) / 4
    row = (2, 224, "seeded", prediction, stats[0], se, *stats[2:])
    return row, mask


def save(fig, stem):
    out = HERE.parent / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", dpi=210, bbox_inches="tight",
                pad_inches=.12, facecolor="white",
                metadata={"CreationDate": None})
    plt.close(fig)


def comparison(rows, mask):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.65))
    fig.subplots_adjust(left=.08, right=.93, bottom=.17, top=.81, wspace=.42)

    a.set_title("(a)  Field 15", loc="left", pad=30, weight="bold")
    a.text(0, 1.05, "Eight chains per HMC estimate", transform=a.transAxes)
    n, pred, obs, se = np.array(rows)[:4, [1, 3, 4, 5]].astype(float).T
    a.plot(n, pred, "o-", lw=1.4, ms=5, color=THEORY, label="Matrix")
    a.errorbar(n + .65, obs, yerr=se, fmt="D", color=INK, ms=5, capsize=3,
               label="HMC", markeredgecolor="white", markeredgewidth=.6)
    a.errorbar(95.35, rows[-1][4], yerr=rows[-1][5], fmt="s", color=TEAL,
               ms=5, capsize=3, label="HMC repeat")
    a.set(xticks=n, xlim=(86, 114), xlabel="Matrix size $N$", ylim=(0, .95),
          ylabel="Fraction in the higher-kurtosis state")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis="y", color=GRID, linewidth=.65)
    a.set_axisbelow(True)
    a.legend(loc="upper left", frameon=False, fontsize=9, handlelength=1.6)

    b.set_title("(b)  Field 2, $N=224$", loc="left", pad=30, weight="bold")
    b.text(0, 1.05, "Low state", color=LOW, transform=b.transAxes,
           weight="bold")
    b.text(.35, 1.05, "High state", color="#ac5914", transform=b.transAxes,
           weight="bold")
    b.text(1.045, 1.05, "High", ha="left", transform=b.transAxes)

    for i, state in enumerate(mask):
        edges = np.flatnonzero(np.diff(state, prepend=False, append=False))
        starts, stops = edges.reshape(-1, 2).T
        intervals = zip(5.025 + starts / 1000, (stops - starts) / 1000)
        b.barh(i, len(state) / 1000, left=5.025, height=.74, color=LOW)
        b.broken_barh(list(intervals), (i - .37, .74), facecolors=HIGH,
                      edgecolors="none")
        b.text(29, i, f"{state.mean():.1%}", ha="left", va="center",
               fontsize=9)

    b.axhline(3.5, color=INK, lw=.6)
    names = [f"{s} {i}" for s in ("Low", "High") for i in range(1, 5)]
    b.set(yticks=range(8), yticklabels=names, ylim=(7.55, -.55),
          xticks=[5, 10, 15, 20, 25, 28], xlim=(5, 28),
          xlabel="Production move (thousands)", ylabel="Starting state")
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    save(fig, "state_occupation")


def continuation():
    raw = load_traces("step8_field15_extension/combined",
                      "B_N256_seed15_*.npz", 0)
    assert raw.shape == (8, 24000)
    blocks = raw.reshape(8, -1, 50).mean(axis=-1)
    counts = (blocks[:, 60:280] < 7.75).sum(axis=1)
    late = (blocks[:, 280:] < 7.75).sum()
    print("Below 7.75 by chain, original", counts, "added total", late)
    print("Original, combined and added means", raw[:, 3000:14000].mean(),
          raw[:, 3000:].mean(), raw[:, 14000:].mean())

    fig, ax = plt.subplots(figsize=(9.4, 3.05))
    x = (np.arange(blocks.shape[1]) + .5) * .05
    ax.axvspan(0, 3, color="#eeeff2")
    ax.axvspan(14, 24, color="#e5f3f0")
    ax.axvline(14, color=TEAL, lw=1)

    for i, series in enumerate(blocks):
        highlight = (i == counts.argmax())
        ax.plot(x, series, color=LOW if highlight else "#7f8a97",
                alpha=1 if highlight else .35, lw=1 if highlight else .6,
                zorder=3 if highlight else 2)

    ax.axhline(7.989, color=THEORY, ls="--", lw=1.5, zorder=4)
    ax.axhline(7.75, color=INK, ls=":", lw=1)
    ax.text(23.7, 7.767, "Exploratory cut at 7.75", ha="right", fontsize=9)
    ax.text(23.7, 8.14, "Matrix prediction 7.989", ha="right", color=THEORY)

    for mid, label in [(1.5, "Excluded"), (8.5, "Original comparison"),
                       (19, "Continuation")]:
        ax.text(mid, 1.04, label, transform=ax.get_xaxis_transform(),
                ha="center", weight="bold", fontsize=9)

    ax.set(xticks=[0, 3, 6, 10, 14, 18, 21, 24], xlim=(0, 24),
           xlabel="Production move (thousands)",
           ylabel="50-move mean kurtosis")
    ax.set_ylim(top=max(8.23, blocks.max() + .02))
    save(fig, "field15_continuation")


def check_estimates(rows):
    """Check every state estimate without rewriting the figures or CSV."""
    with (HERE / "state_estimates.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        expected = list(reader)

    if len(rows) != len(expected):
        raise ValueError("Unexpected number of state estimates")

    for row, saved in zip(rows, expected):
        if list(map(str, row[:3])) != saved[:3]:
            raise ValueError(f"Unexpected state identifiers {saved[:3]}")

        values = np.asarray(saved[3:], dtype=float)
        np.testing.assert_allclose(row[3:], values, rtol=1e-10, atol=1e-12)

    print(f"Verified all {len(rows)} rows of state_estimates.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Check state estimates without writing files")
    args = parser.parse_args()

    mpl.rcParams.update({"font.family": "STIXGeneral",
                         "mathtext.fontset": "stix",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK, "text.color": INK,
                         "axes.labelcolor": INK, "font.size": 10,
                         "axes.titlesize": 12, "pdf.fonttype": 42})
    rows = field_15()
    row, mask = field_2()

    if args.check:
        check_estimates(rows + [row])
        raise SystemExit(0)

    with (HERE / "state_estimates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["field", "N", "batch", "forecast", "observed",
                         "se", "low_kurtosis", "high_kurtosis", "switches"])
        writer.writerows(rows + [row])

    comparison(rows, mask)
    continuation()
