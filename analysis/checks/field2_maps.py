"""Plot the registered means and matrix predictions from conditional_flows."""

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from compare_states import HERE, INK, ROOT, save


sys.path.insert(0, str(ROOT / "analysis/plots_n256"))
from collect import common_frame, maps


def load_pairs():
    pairs = []
    errors = []

    for label in ("low", "high"):
        with np.load(HERE / f"registered_{label}.npz") as data:
            pair = np.stack([data["mean"], data[label]])

        errors.append(np.linalg.norm(pair[0] - pair[1])
                      / np.linalg.norm(pair[0]))
        pairs.extend(common_frame(pair))

    points = np.radians([-45, 135, 45, -135])
    basis = maps.harmonics(np.zeros(4), points, 16)[0]
    values = np.array(pairs) @ basis.T
    print("Principal-axis endpoints in plot order", values)
    return np.array(pairs), errors


def draw_maps(pairs, errors):
    raster = maps._mollweide(pairs)
    colors = mpl.colormaps["RdBu_r"].resampled(1025)
    norm = mpl.colors.Normalize(-2.4, 2.4)
    assert np.abs(raster).max() < norm.vmax

    fig, axes = plt.subplots(2, 2, figsize=(8.9, 4.6))
    fig.subplots_adjust(left=.17, right=.99, bottom=.17, top=.89,
                        wspace=.05, hspace=.13)
    for ax, data in zip(axes.flat, raster):
        maps._panel(ax, data, colors, norm)

    for ax, title in zip(axes[0], ("Conditional HMC mean", "Matrix theory")):
        ax.set_title(title, weight="bold", fontsize=12, pad=8)

    for ax, name, error in zip(axes[:, 0], ("Low", "High"), errors):
        ax.text(-.05, .58, f"{name} state", transform=ax.transAxes,
                ha="right", va="center", weight="bold", fontsize=11)
        ax.text(-.05, .42, f"{error:.2%} error", transform=ax.transAxes,
                ha="right", va="center", fontsize=10)

    cax = fig.add_axes([.37, .079, .422, .033])
    scale = mpl.cm.ScalarMappable(cmap=colors, norm=norm)
    bar = fig.colorbar(scale, cax=cax, orientation="horizontal",
                       ticks=np.arange(-2, 3))
    bar.outline.set_linewidth(.4)
    fig.text(.34, .094, "Smoothed vorticity", ha="right", va="center")
    save(fig, "field2_conditional")


if __name__ == "__main__":
    mpl.rcParams.update({"font.family": "STIXGeneral", "text.color": INK,
                         "font.size": 10,
                         "pdf.fonttype": 42})
    draw_maps(*load_pairs())
